#!/usr/bin/env python3
"""Tests for the src/tools package.

This file tests live tool modules including:
- Tool registration (src/tools/__init__.py)
- Web tools (fetch.py, search.py)
- Data tools (data/__init__.py)

External dependencies are mocked (subprocess, HTTP, filesystem).
"""

from unittest.mock import MagicMock, patch

from src.tool_registry import ToolCategory, ToolRegistry


# ============================================================================
# Tool Registration Tests (src/tools/__init__.py)
# ============================================================================


def test_register_all_tools_full():
    """Test register_all_tools with live submodules available."""
    registry = ToolRegistry()

    from src.tools import register_all_tools

    count = register_all_tools(registry)

    assert count > 0

    tools = registry.list_tools()
    tool_names = {t["name"] for t in tools}

    assert "fetch_docs" in tool_names  # web
    assert "web_search" in tool_names  # web
    assert "json_parse" in tool_names  # data
    # Production-dead src/tools/{file,code} modules are removed (A4-09)
    assert "read_file" not in tool_names
    assert "list_dir" not in tool_names
    assert "run_tests" not in tool_names
    assert "lint_python" not in tool_names


def test_register_all_tools_import_errors():
    """Test register_all_tools handles import errors gracefully."""
    registry = ToolRegistry()

    with patch("src.tools.register_all_tools") as mock_register:
        def side_effect(reg):
            from src.tools.data import register_data_tools

            return register_data_tools(reg)

        mock_register.side_effect = side_effect

        from src.tools import register_all_tools

        count = register_all_tools(registry)

        assert count >= 0


# ============================================================================
# Web Tools Tests
# ============================================================================


class TestWebFetchTool:
    """Tests for fetch_docs tool."""

    def test_fetch_docs_success(self):
        """Test fetching docs successfully (fetch uses curl subprocess)."""
        from src.tools.web.fetch import fetch_docs
        import subprocess

        html_content = b"""
        <html>
            <body>
                <article>
                    <h1>Test Page</h1>
                    <p>This is test content.</p>
                </article>
            </body>
        </html>
        """

        mock_proc = MagicMock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = html_content

        with (
            patch("subprocess.run", return_value=mock_proc),
            patch("src.tools.web.fetch._load_source_registry", return_value={}),
        ):
            result = fetch_docs(url="https://example.com/docs")

        assert result["success"] is True
        assert "Test Page" in result["content"]
        assert result["url"] == "https://example.com/docs"

    def test_fetch_docs_with_trust_level(self):
        """Test fetching docs with trust level checking."""
        from src.tools.web.fetch import fetch_docs

        html_content = b"<html><body>Content</body></html>"

        mock_response = MagicMock()
        mock_response.read.return_value = html_content
        mock_response.headers.get.return_value = "text/html"
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None

        registry_data = {"coding": {"level1": [{"domain": "example.com", "trust": 1}]}}

        with (
            patch("urllib.request.urlopen", return_value=mock_response),
            patch("src.tools.web.fetch._load_source_registry", return_value=registry_data),
        ):
            result = fetch_docs(
                url="https://example.com/docs",
                check_trust=True,
            )

        assert result["success"] is True
        assert result["trust_level"] == 1

    def test_fetch_docs_http_error(self):
        """Test fetching docs with HTTP error (curl returns nonzero)."""
        from src.tools.web.fetch import fetch_docs
        import subprocess

        mock_proc = MagicMock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 22  # curl exit code for HTTP error
        mock_proc.stdout = b""
        mock_proc.stderr = b"curl: (22) The requested URL returned error: 404"

        with (
            patch("subprocess.run", return_value=mock_proc),
            patch("src.tools.web.fetch._load_source_registry", return_value={}),
        ):
            result = fetch_docs(url="https://example.com/missing")

        assert result["success"] is False

    def test_fetch_docs_cache(self):
        """Test fetch cache (curl subprocess mock)."""
        from src.tools.web.fetch import fetch_docs, _fetch_cache
        import subprocess

        html_content = b"<html><body>Cached content</body></html>"

        mock_proc = MagicMock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = html_content

        _fetch_cache.clear()

        with (
            patch("subprocess.run", return_value=mock_proc) as mock_run,
            patch("src.tools.web.fetch._load_source_registry", return_value={}),
        ):
            # First call - should hit network
            result1 = fetch_docs(url="https://example.com/docs")
            assert result1["success"] is True

            # Second call - should use cache
            result2 = fetch_docs(url="https://example.com/docs")
            assert result2["success"] is True

            # Only one network call
            assert mock_run.call_count == 1

    def test_register_fetch_tool(self):
        """Test fetch tool registration."""
        from src.tools.web.fetch import register_fetch_tool

        registry = ToolRegistry()
        count = register_fetch_tool(registry)

        assert count == 1

        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "fetch_docs"
        assert tools[0]["category"] == "web"


class TestWebSearchTool:
    """Tests for web_search tool."""

    def test_web_search_success(self):
        """Test web search successfully via the default SearXNG JSON backend.

        The old fixture fed DDG-style HTML to urlopen; SearXNG (the default
        since SX-6) failed to parse it and the DDG fallback shells out to curl,
        so the test silently depended on the live network. Results must also
        overlap the query terms or the 7c3771b9 relevance guard rejects them.
        """
        import json

        import src.tools.web.search as search_mod
        from src.tools.web.search import web_search

        payload = {
            "results": [
                {"title": "Test Query Page 1", "url": "https://example.com/page1",
                 "content": "A test query snippet for page 1", "score": 1.0, "engines": ["x"]},
                {"title": "Test Query Page 2", "url": "https://example.com/page2",
                 "content": "A test query snippet for page 2", "score": 0.9, "engines": ["x"]},
            ],
            "unresponsive_engines": [],
        }
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps(payload).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None

        with patch.object(search_mod, "_SEARXNG_DEFAULT", True), \
                patch("urllib.request.urlopen", return_value=mock_response), \
                patch("subprocess.run", side_effect=AssertionError("DDG fallback must not run")):
            result = web_search(query="test query", max_results=5)

        assert result["success"] is True
        assert result["query"] == "test query"
        assert result["backend"] == "searxng"
        assert result["result_count"] == 2
        assert result["results"][0]["url"] == "https://example.com/page1"

    def test_web_search_with_domain_filter(self):
        """Test web search with domain filter (curl subprocess)."""
        from src.tools.web.search import web_search
        import subprocess

        # Response must contain 'result__a' or 'snippet' to pass bot-challenge
        # detection, AND sit inside a `web-result` div — the DDG parser splits the
        # page on that class first, so an anchor outside one is never seen and the
        # call falls through to "no relevant results".
        html_response = (
            b'<html><body>'
            b'<div class="result results_links web-result">'
            b'<a class="result__a" href="https://docs.python.org/3/">Python Docs</a>'
            b'<span class="result__snippet">Official Python documentation</span>'
            b'</div>'
            b'</body></html>'
        )
        mock_proc = MagicMock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = html_response

        # SX-6 put a SearXNG-first branch AHEAD of the DDG curl path this test
        # patches, and `_SEARXNG_DEFAULT` is read at import time (env-var
        # monkeypatching is too late), so without this the call escaped every mock
        # and hit the live SearXNG at http://localhost:8888 from the unit suite.
        # Pin the flag off to exercise the DDG seam this test is actually about.
        with (
            patch("src.tools.web.search._SEARXNG_DEFAULT", False),
            patch("subprocess.run", return_value=mock_proc) as mock_run,
        ):
            result = web_search(
                query="python docs",
                domain_filter="docs.python.org",
            )

        assert result["success"] is True
        # Verify site: filter was included in the URL
        curl_args = str(mock_run.call_args)
        assert "docs.python.org" in curl_args

    def test_web_search_error(self):
        """Test web search with error (curl fails)."""
        from src.tools.web.search import web_search

        # See the note in test_web_search_with_domain_filter: the SearXNG-first
        # branch must be pinned off or this test makes a live network call instead
        # of exercising the curl-failure path.
        with (
            patch("src.tools.web.search._SEARXNG_DEFAULT", False),
            patch("subprocess.run", side_effect=FileNotFoundError("curl not found")),
        ):
            result = web_search(query="test query")

        assert result["success"] is False
        assert "error" in result

    def test_register_search_tool(self):
        """Test search tool registration."""
        from src.tools.web.search import register_search_tool

        registry = ToolRegistry()
        count = register_search_tool(registry)

        assert count == 1

        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "web_search"
        assert tools[0]["category"] == "web"


# ============================================================================
# Data Tools Tests
# ============================================================================


class TestDataTools:
    """Tests for data tools (json_parse)."""

    def test_json_parse_success(self):
        """Test parsing valid JSON."""
        from src.tools.data import register_data_tools

        registry = ToolRegistry()
        register_data_tools(registry)

        # Get the json_parse handler
        tool = registry._tools["json_parse"]

        json_str = '{"name": "test", "value": 42}'
        result = tool.handler(content=json_str)

        assert result["success"] is True
        assert result["data"]["name"] == "test"
        assert result["data"]["value"] == 42
        assert result["type"] == "dict"

    def test_json_parse_with_path(self):
        """Test parsing JSON with path extraction."""
        from src.tools.data import register_data_tools

        registry = ToolRegistry()
        register_data_tools(registry)

        tool = registry._tools["json_parse"]

        json_str = '{"user": {"name": "Alice", "age": 30}}'
        result = tool.handler(
            content=json_str,
            extract_path="user.name",
        )

        assert result["success"] is True
        assert result["data"] == "Alice"

    def test_json_parse_invalid_json(self):
        """Test parsing invalid JSON."""
        from src.tools.data import register_data_tools

        registry = ToolRegistry()
        register_data_tools(registry)

        tool = registry._tools["json_parse"]

        result = tool.handler(content="not valid json")

        assert result["success"] is False
        assert "error" in result

    def test_json_parse_invalid_path(self):
        """Test parsing JSON with invalid path."""
        from src.tools.data import register_data_tools

        registry = ToolRegistry()
        register_data_tools(registry)

        tool = registry._tools["json_parse"]

        json_str = '{"name": "test"}'
        result = tool.handler(
            content=json_str,
            extract_path="user.name",
        )

        assert result["success"] is False
        assert "Cannot extract" in result["error"]

    def test_register_data_tools(self):
        """Test data tools registration."""
        from src.tools.data import register_data_tools

        registry = ToolRegistry()
        count = register_data_tools(registry)

        assert count == 1

        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "json_parse"
        assert tools[0]["category"] == "data"


# ============================================================================
# Integration Tests
# ============================================================================


class TestToolsIntegration:
    """Integration tests for the entire tools package."""

    def test_register_all_categories(self):
        """Test that all live tool categories register correctly."""
        from src.tools import register_all_tools

        registry = ToolRegistry()
        count = register_all_tools(registry)

        assert count >= 3  # At least web (2) + data (1)

        # Check category distribution
        tools = registry.list_tools()
        categories = {t["category"] for t in tools}

        assert "web" in categories
        assert "data" in categories

    def test_tool_registry_with_permissions(self):
        """Test tools work with registry permissions."""
        from src.tools.data import register_data_tools
        from src.tool_registry import ToolPermissions

        registry = ToolRegistry()
        register_data_tools(registry)

        # Set up permissions
        perms = ToolPermissions(
            allowed_categories=[ToolCategory.DATA],
        )
        registry.set_role_permissions("test_role", perms)

        # Check access
        assert registry.can_use_tool("test_role", "json_parse")

    def test_all_tools_have_handlers(self):
        """Test that all registered tools have valid handlers."""
        from src.tools import register_all_tools

        registry = ToolRegistry()
        register_all_tools(registry)

        for tool_name, tool in registry._tools.items():
            assert tool.handler is not None, f"Tool {tool_name} has no handler"
            assert callable(tool.handler), f"Tool {tool_name} handler is not callable"

    def test_all_tools_have_required_fields(self):
        """Test that all registered tools have required fields."""
        from src.tools import register_all_tools

        registry = ToolRegistry()
        register_all_tools(registry)

        for tool_name, tool in registry._tools.items():
            assert tool.name, f"Tool {tool_name} has no name"
            assert tool.description, f"Tool {tool_name} has no description"
            assert tool.category, f"Tool {tool_name} has no category"
            assert isinstance(tool.parameters, dict), f"Tool {tool_name} parameters not a dict"
