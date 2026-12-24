"""Golden render adapter, native trigger regression, and manifest policy tests."""

import hashlib
import json
import os
import subprocess
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError

import pytest

from src.runtime import ds41f_render_diff as diff
from src.runtime.bwrap_isolation import (
    BwrapUnavailableError,
    ProbeResult,
    build_bwrap_argv,
    plan_isolation,
)
from src.runtime.pier_allowlist import OutboundOrigin, parse_pier_allowlist

# Outputs of the pinned upstream encoder, independent of the llama.cpp renderer.
GOLDEN_SHA256 = """
43f80a4e324854dae1aaba6159eb93cee757c4313e0a6d850ac16201e07830cb
040ffb932605f85bc82c430d7e1aab0eb23b1caf1394b8fd7d7f4da03ec4f070
a72ecaea51afac582967cb6accbd164a9b0623d92b8e3edd3f5d47c73407f761
027369dc927b355931a8dfa24cbce6864c057eba32951220950464e90d23a77f
0e8ae11073ba1d953f23e31d043c94927f27b86310eef4890542e1eebc76dbab
25e8a5989d47825fcaf80ec72b83913d4b928a429d1dfd94e0fa51f3b5f5129e
33bde571c9db2198ddb2c377daec233ae9d6d9f88f1c75889e6c51fa039c27f7
30eae78af091b925c925fae9156e82a34349f0a804f565dfa22d3bbbb42980ec
f51038d643d55991796f9f10780d0819365a1bbe1bc8bc7bd6ea1532218a7bd4
7ab918af948f567bad17e778fc74f438aee78eab86fc1fc24492412b61e38e69
9593ca207a6838df59bd2f383be94c42dc57c549e247e682163d83cbcc6d6776
35024cd1e7f685df77469a5b80ff69c01c88411aae6a4559f169391dbb666490
d0eeb7e698420a7281845df702f6464fb0c1733008ba2214ed9a2c0c0d52dda3
b69d4aa07d5c9e60d0e8ac9fc9410c7022e0466351c51e4e8d416d9623cb0310
68aac4086357b0b32fe8fa883c5a4fd1343d44a519acd8ecbd699184434b67e7
e702046cf1941c0acb2cf8231a8a68a2d8729447d0865e391f5410473f25cdff
4b0525a8dbccc06c1cd8f56451a24bd1936e659dd1509795783bcc1c3cdeabbb
7a4428165b250076dc9f8856591fcda07e6318ed8c86427187bd492b9d4e67ac
94a3c6305c54cb58754e0f7d3940514ab52a703962c00c575cb43979975173cd
69af5cb5e231144cb53c2ca98ffc3f782d03d89b03779bb0df0e04a0a14f18b4
""".split()


@pytest.fixture
def upstream_encoder():
    path = os.environ.get("DS41F_ENCODER")
    if not path:
        pytest.skip("set DS41F_ENCODER to run the pinned upstream golden checks")
    return diff.load_encoder(Path(path))


def test_pinned_golden_prompts(upstream_encoder):
    cases = diff.conversations()
    actual = [hashlib.sha256(case.golden(upstream_encoder).encode()).hexdigest() for case in cases]
    assert actual == GOLDEN_SHA256


def test_all_twenty_cases_pass_distinct_requests_and_golden_inputs():
    cases = diff.conversations()
    assert len({case.name for case in cases}) == 20
    assert len({json.dumps(case.request()) for case in cases}) == 20
    for case in cases:
        assert len(case.messages) >= 3
        assert {"user", "assistant"} <= {message["role"] for message in case.messages}

        def encode(messages, **kwargs):
            if case.tools:
                assert messages[0]["role"] == "system"
                assert messages[0]["tools"] == list(case.tools)
            assert kwargs == {
                "thinking_mode": "thinking" if case.thinking else "chat",
                "drop_thinking": not case.preserve_thinking,
                "reasoning_effort": case.effort,
            }
            messages[-1].clear()
            return "golden\r\n"

        def render(body):
            assert body["messages"] == list(case.messages)
            fields = body["chat_template_kwargs"]
            assert fields["enable_thinking"] is case.thinking
            assert fields["preserve_thinking"] is case.preserve_thinking
            assert fields.get("reasoning_effort") == case.effort
            if case.tools:
                assert body["tools"] == list(case.tools)
                assert body["parallel_tool_calls"] is True
            if case.stop:
                assert body["stop"] == list(case.stop)
            body["messages"][-1].clear()
            return "golden\r\n"

        assert diff.compare(case, encode, render)["status"] == "match"


@pytest.mark.parametrize(
    ("golden", "rendered", "offset"),
    [("é\r\nx", "ê\r\nx", 1), ("東京\n", "東京", 6), ("a", "ab", 1), ("é", "e\u0301", 0)],
)
def test_byte_receipt_round_trips(golden, rendered, offset):
    case = diff.conversations()[0]
    row = diff.compare(case, lambda *a, **k: golden, lambda body: rendered)
    assert json.loads(json.dumps(row)) == {
        "fixture": case.name,
        "feature": case.feature,
        "status": "byte-mismatch",
        "first_byte": offset,
        "golden": golden,
        "rendered": rendered,
    }


@pytest.fixture
def template_server():
    seen = []
    replies = {}
    props = {
        "model_path": f"/test/{diff.MODEL}.gguf",
        "build_info": "test-build",
        "chat_template": "{{ messages }}",
        "modalities": {"vision": False},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, None))
            self.reply(200, props)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            self.reply(*replies.get(self.path, (200, {"prompt": "答\r\n"})))

        def reply(self, status, value):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", props, replies, seen
        finally:
            server.shutdown()
            thread.join()


def test_template_http_receipts_and_cli_status(template_server, monkeypatch, tmp_path, capsys):
    base, props, replies, seen = template_server
    source = "def encode_messages(*args, **kwargs): return '答\\r\\n'\n"
    encoder = tmp_path / "encoding.py"
    encoder.write_text(source)
    with pytest.raises(ValueError, match="pinned"):
        diff.load_encoder(encoder)
    monkeypatch.setattr(diff, "ENCODER_SHA256", hashlib.sha256(source.encode()).hexdigest())
    argv = ["--encoder", str(encoder), "--server", base]
    assert diff.main(argv) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert (
        receipt["llama_cpp"]["template_sha256"]
        == hashlib.sha256(props["chat_template"].encode()).hexdigest()
    )
    assert [row["status"] for row in receipt["results"]] == ["match"] * 19 + [
        "unsupported-modality",
    ]
    assert [route for route, _ in seen] == ["/props", *(["/apply-template"] * 19), "/props"]
    assert seen[10][1]["parallel_tool_calls"] is True
    assert seen[17][1]["stop"] == ["<｜end▁of▁sentence｜>", "</think>"]

    replies["/apply-template"] = (400, {"error": {"message": "unsupported chat role"}})
    assert diff.main([*argv, "--receipt-only"]) == 0
    status = json.loads(capsys.readouterr().out)["results"][0]
    assert status["status"] == "template-rejection"
    assert status["http_status"] == 400
    assert status["error"] == replies["/apply-template"][1]
    assert status["golden"] == "答\r\n"

    props["modalities"]["vision"] = True
    replies.clear()
    assert diff.main(argv) == 0
    replies["/apply-template"] = (500, {"error": {"message": "server failed"}})
    with pytest.raises(HTTPError, match="500"):
        diff.main([*argv, "--receipt-only"])


def test_live_template(upstream_encoder):
    origin = os.environ.get("DS41F_RENDER_SERVER")
    if not origin:
        pytest.skip("set DS41F_RENDER_SERVER to run the llama.cpp template differential")
    renderer = diff.LlamaTemplate(origin)
    identity = renderer.identity()
    results = [
        diff.compare(case, upstream_encoder, renderer, vision=identity["vision"])
        for case in diff.conversations()
    ]
    assert renderer.identity() == identity
    gaps = {row["fixture"]: row for row in results if row["status"] != "match"}
    expected = {}
    if identity["vision"] is False:
        expected["interleaved-image"] = ("unsupported-modality", None, None)
    if (
        identity["build"] == "b11518-b50185a54"
        and identity["template_sha256"]
        == "155faec5ab13d0afdc1414d704571519555d399776e65d9eff0abd6e74f83ff3"
    ):
        expected.update(
            {
                "think-keep": (
                    "byte-mismatch",
                    188,
                    "040ffb932605f85bc82c430d7e1aab0eb23b1caf1394b8fd7d7f4da03ec4f070",
                ),
                "reverse-results": (
                    "byte-mismatch",
                    2001,
                    "336e49426695326211837a475d933ff50dcd6052287f6b56214cbed2c284d333",
                ),
            }
        )
    actual = {
        name: (
            row["status"],
            row.get("first_byte"),
            hashlib.sha256(row["rendered"].encode()).hexdigest() if "rendered" in row else None,
        )
        for name, row in gaps.items()
    }
    assert actual == expected, gaps


def test_manifest_opt_in_and_canonicalization(monkeypatch):
    manifest = tomllib.loads("""
allow_internet = false
agent_url = "https://ignored.example"
[pier_allowlist]
enabled = true
outbound_urls = [
    "https://LLM.example/v1", "https://llm.example:443/alternate",
    "http://127.0.0.1:8074/v1", "http://[2001:0DB8::1]/v1",
    "https://llm.example:8443"
]
""")
    monkeypatch.setenv("HTTPS_PROXY", "https://ignored-proxy.example")
    assert parse_pier_allowlist(manifest) == (
        OutboundOrigin("http", "127.0.0.1", 8074),
        OutboundOrigin("http", "2001:db8::1", 80),
        OutboundOrigin("https", "llm.example", 443),
        OutboundOrigin("https", "llm.example", 8443),
    )
    assert parse_pier_allowlist({"agent_url": manifest["agent_url"]}) == ()
    assert parse_pier_allowlist({"pier_allowlist": {}}) == ()
    assert parse_pier_allowlist({"pier_allowlist": {"enabled": False, "outbound_urls": []}}) == ()


@pytest.mark.parametrize(
    "section",
    [
        None,
        [],
        {"extra": True},
        {"enabled": 1},
        {"outbound_urls": "https://a"},
        {"outbound_urls": ["https://a"]},
        {"enabled": True},
    ],
)
def test_invalid_manifest_schema_fails_closed(section):
    with pytest.raises(ValueError):
        parse_pier_allowlist({"allow_internet": False, "pier_allowlist": section})


@pytest.mark.parametrize("internet", [None, True, 0, "false"])
def test_allow_internet_must_be_explicit_boolean_false(internet):
    with pytest.raises(ValueError, match="allow_internet"):
        parse_pier_allowlist(
            {
                "allow_internet": internet,
                "pier_allowlist": {"enabled": True, "outbound_urls": ["https://a"]},
            }
        )


@pytest.mark.parametrize(
    "url",
    [
        1,
        None,
        "file:///tmp/x",
        "//example.test",
        "https:///v1",
        "https://*.example.test",
        "https://a:b@host/v1",
        "http://host:0",
        "http://host:",
        "http://host:65536",
        "http://host:abc",
        "http://[::1]:80x",
        "http://[::1]suffix",
        "http://[fe80::1%25eth0]",
        "http://[::ffff:127.0.0.1]",
        "http://a./",
        "http://a..b",
        "http://-a",
        "http://é.com",
        "http://127.1",
        "http://2130706433",
        "http://0x7f000001",
        "http://0177.0.0.1",
        "http://a\\b",
        "http://a/v1\n",
        "http://a?x",
        "http://a/#",
        "http://a%2eb",
        " http://a",
        "http://a\x7f",
        "http://a/" + "a b",
    ],
)
def test_invalid_endpoint_fails_closed(url):
    with pytest.raises(ValueError):
        parse_pier_allowlist(
            {"allow_internet": False, "pier_allowlist": {"enabled": True, "outbound_urls": [url]}}
        )


def test_default_bwrap_policy_with_opt_in_manifest():
    baselines = build_bwrap_argv(["true"], base_env={}, path_exists=lambda _: False)
    assert "--unshare-net" in baselines
    parse_pier_allowlist(
        {
            "allow_internet": False,
            "pier_allowlist": {"enabled": True, "outbound_urls": ["http://localhost:8074"]},
        }
    )
    assert build_bwrap_argv(["true"], base_env={}, path_exists=lambda _: False) == baselines
    with pytest.raises(BwrapUnavailableError, match="fail-closed"):
        plan_isolation(["true"], base_env={}, probe=ProbeResult(False, None, "test"))


# Exercise the compiled llama.cpp trigger and sampler entry points with a vocab-only GGUF.
NATIVE_TRIGGER_TEST = r"""
#include "llama-grammar.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>

using Clock = std::chrono::steady_clock;
using Grammar = std::unique_ptr<llama_grammar, decltype(&llama_grammar_free_impl)>;

constexpr const char * HEADER = "<|message_model|>";
constexpr const char * HEADER_TRIGGER = R"(<\|message_model\|>([^<]))";
constexpr const char * INITIAL_TRIGGER = R"(^[^<]+$)";
constexpr const char * RULES = R"(root ::= "fetch:ok" | "read:yes")";

Grammar make_grammar(const llama_vocab * vocab, bool lazy, std::vector<const char *> triggers) {
    auto * ptr = llama_grammar_init_impl(
        vocab, RULES, "root", lazy, triggers.data(), triggers.size(), nullptr, 0);
    assert(ptr);
    return Grammar(ptr, llama_grammar_free_impl);
}

llama_token byte_token(const llama_vocab * vocab, char ch) {
    llama_token token;
    assert(llama_tokenize(vocab, &ch, 1, &token, 1, false, false) == 1);
    char piece[8];
    assert(llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false) == 1);
    assert(piece[0] == ch);
    return token;
}

std::vector<bool> mask(const llama_vocab * vocab, const llama_grammar & grammar) {
    std::vector<llama_token_data> data;
    for (llama_token tok = 0; tok < llama_vocab_n_tokens(vocab); ++tok) {
        data.push_back({tok, 0.0f, 0.0f});
    }
    llama_token_data_array candidates = {data.data(), data.size(), -1, false};
    llama_grammar_apply_impl(grammar, &candidates);
    assert(candidates.size == data.size());
    std::vector<bool> result(data.size());
    for (const auto & token : data) {
        result[token.id] = std::isfinite(token.logit);
    }
    return result;
}

void check_activation(const llama_vocab * vocab, const std::string & prefix,
                      const std::string & call, bool initial) {
    auto triggers = std::vector<const char *>{HEADER_TRIGGER};
    if (initial) {
        triggers.push_back(INITIAL_TRIGGER);
    }
    auto lazy = make_grammar(vocab, true, triggers);
    auto eager = make_grammar(vocab, false, {});

    const auto unmasked = mask(vocab, *lazy);
    assert(std::all_of(unmasked.begin(), unmasked.end(), [](bool value) { return value; }));
    const auto required = mask(vocab, *eager);
    assert(!required[byte_token(vocab, 'x')]);
    assert(required[byte_token(vocab, call.front())]);

    for (char ch : prefix) {
        llama_grammar_accept_impl(*lazy, byte_token(vocab, ch));
        assert(lazy->awaiting_trigger);
    }
    assert(mask(vocab, *lazy) == unmasked);

    for (size_t i = 0; i < call.size(); ++i) {
        const auto token = byte_token(vocab, call[i]);
        const auto start = Clock::now();
        llama_grammar_accept_impl(*lazy, token);
        const auto elapsed = Clock::now() - start;
        if (i == 0) {
            assert(!lazy->awaiting_trigger);  // Same token that completes the trigger.
            assert(lazy->trigger_buffer.empty() && lazy->trigger_buffer_positions.empty());
            std::cout << "activation_tokens=1 activation_ns="
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << "\n";
        } else {
            assert(mask(vocab, *eager)[token]);
        }
        llama_grammar_accept_impl(*eager, token);
        const auto eager_mask = mask(vocab, *eager);
        assert(eager_mask == mask(vocab, *lazy));
        assert(eager_mask[llama_vocab_eos(vocab)] == (i + 1 == call.size()));
    }
}

void check_regex(bool expect_fixed) {
    using namespace std::regex_constants;
    const std::string pattern = "^([a-z]+)$";
    const auto full = llama_grammar_trigger_pattern{pattern, std::regex(pattern, ECMAScript | multiline)};
    const std::string partial = "<think>\nfetch\n</think>";
    assert(full.find("fetch") == 0);
    assert(full.find("<think>") == std::string::npos);

    // Multiline makes the old fallback observably wrong on libstdc++ as well.
    std::smatch match;
    assert(!std::regex_match(partial, match, full.regex));
    assert(std::regex_search(partial, match, full.regex) && match.position() == 8);
    assert(full.find(partial) == (expect_fixed ? std::string::npos : 8));

    const auto header = llama_grammar_trigger_pattern{HEADER_TRIGGER, std::regex(HEADER_TRIGGER)};
    const std::string prefix = std::string("prose\n") + HEADER;
    assert(header.find(prefix) == std::string::npos);
    assert(header.find(prefix + "<|content_thinking|>") == std::string::npos);
    assert(header.find(prefix + "f") == prefix.size());

    const std::string miss(128, '<');
    size_t misses = 0;
    const auto start = Clock::now();
    for (size_t i = 0; i < 2048; ++i) {
        misses += full.find(miss) == std::string::npos;
    }
    assert(misses == 2048);
    std::cout << "full_match_miss_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count()
              << " samples=" << misses << "\n";
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    check_regex(std::string(argv[2]) == "fixed");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    assert(model);
    const auto * vocab = llama_model_get_vocab(model.get());

    check_activation(vocab, std::string(HEADER) + "<|content_text|>prose<|end_message|>" + HEADER,
                     "fetch:ok", false);
    check_activation(vocab, "", "read:yes", true);  // Inkling 1, header already in prompt.
    check_activation(vocab, std::string("continued prose") + HEADER, "read:yes", false);
}
"""


@pytest.mark.parametrize("grammar_fast_apply", ["0", "1"])
def test_native_inkling_trigger_latency_and_masks(tmp_path, grammar_fast_apply):
    root_value = os.environ.get("DS41F_LLAMA_SRC")
    lib_value = os.environ.get("DS41F_LLAMA_LIB_DIR")
    if not root_value and not lib_value:
        pytest.skip("set DS41F_LLAMA_SRC and DS41F_LLAMA_LIB_DIR for native sampler regression")
    assert root_value and lib_value, "native sampler needs both matching source and library paths"
    root, lib = Path(root_value).resolve(), Path(lib_value).resolve()
    mode = os.environ.get("DS41F_INKLING_TRIGGER", "fixed")
    assert mode in {"fixed", "baseline"}
    source = tmp_path / "inkling_regression.cpp"
    source.write_text(NATIVE_TRIGGER_TEST)
    binary = tmp_path / "inkling_regression"
    pin = ["nice", "-n", "19", "taskset", "-c", "20-23"]
    build = subprocess.run(
        [
            *pin,
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root / "src"),
            "-I",
            str(root / "include"),
            "-I",
            str(root / "ggml/include"),
            str(source),
            "-L",
            str(lib),
            f"-Wl,-rpath,{lib}",
            "-lllama",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run(
        [*pin, str(binary), str(root / "models/ggml-vocab-gpt-2.gguf"), mode],
        cwd=tmp_path,
        env={
            **os.environ,
            "LLAMA_GRAMMAR_FAST_APPLY": grammar_fast_apply,
            "LLAMA_GRAMMAR_PREFIX_TRIE": "0",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.count("activation_tokens=1") == 3
    assert "samples=2048" in run.stdout
    print(run.stdout, end="")
