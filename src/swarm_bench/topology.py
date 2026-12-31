"""Static participant and channel policy for a local benchmark run."""

import re
import tomllib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Channel:
    members: frozenset[str]
    posters: frozenset[str]
    mention_only: bool


@dataclass(frozen=True)
class Topology:
    participants: frozenset[str]
    contacts: Mapping[str, frozenset[str]]
    channels: Mapping[str, Channel]

    @classmethod
    def from_toml(cls, source: str) -> "Topology":
        """Parse participants, symmetric contacts, and explicit channel grants."""
        data = tomllib.loads(source)

        def names(items: object) -> frozenset[str]:
            if not isinstance(items, list) or any(
                not isinstance(item, str) or not IDENTIFIER.fullmatch(item) for item in items
            ):
                raise ValueError("expected an array of identifiers")
            return frozenset(items)

        if data.keys() - {"participants", "contacts", "channels"}:
            raise ValueError("unknown topology setting")
        participants = names(data.get("participants"))
        if not participants:
            raise ValueError("at least one participant is required")
        contacts = {name: set() for name in participants}
        contact_table = data.get("contacts", {})
        channel_table = data.get("channels", {})
        if not isinstance(contact_table, dict) or not isinstance(channel_table, dict):
            raise ValueError("contacts and channels must be TOML tables")
        for sender, peers in contact_table.items():
            peers = names(peers)
            if sender not in participants or peers - participants or sender in peers:
                raise ValueError("invalid contact grant")
            for peer in peers:
                contacts[sender].add(peer)
                contacts[peer].add(sender)
        channels = {}
        for name, rules in channel_table.items():
            if (
                not IDENTIFIER.fullmatch(name)
                or not isinstance(rules, dict)
                or rules.keys() - {"members", "posters", "mention_only"}
            ):
                raise ValueError("invalid channel policy")
            members = names(rules.get("members", []))
            posters = names(rules.get("posters", []))
            mention_only = rules.get("mention_only", False)
            if members - participants or posters - members or not isinstance(mention_only, bool):
                raise ValueError("invalid channel grant")
            channels[name] = Channel(members, posters, mention_only)
        return cls(
            participants,
            MappingProxyType({name: frozenset(peers) for name, peers in contacts.items()}),
            MappingProxyType(channels),
        )
