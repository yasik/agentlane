"""Public configuration and authorization contracts for MCP tools."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from math import isfinite
from types import MappingProxyType
from typing import Any, Protocol, Self, cast, runtime_checkable

from ._errors import MCPDiscoveryError
from ._redaction import contains_secret_key, redact_known_secrets
from ._validation import validate_http_url


@dataclass(frozen=True, slots=True)
class MCPClientLimits:
    """Resource limits for one application-owned MCP client manager."""

    max_connections: int = 64
    """Maximum simultaneous active and retiring connections in the pool."""

    idle_timeout_seconds: float = 300.0
    """Seconds an idle connection remains open before automatic retirement."""

    shutdown_timeout_seconds: float = 10.0
    """Seconds to wait for connection cleanup before raising `MCPShutdownTimeoutError`."""

    def __post_init__(self) -> None:
        _require_int_at_least(self.max_connections, "max_connections", 1)
        _require_positive_timeout(self.idle_timeout_seconds, "idle timeout")
        _require_positive_timeout(self.shutdown_timeout_seconds, "shutdown timeout")


@dataclass(frozen=True, slots=True)
class MCPRemoteTool:
    """Discovered MCP tool metadata before native harness binding."""

    name: str
    """Original tool name advertised by the MCP server."""

    description: str | None
    """Optional human-readable tool description from the server."""

    input_schema: dict[str, Any]
    """JSON Schema for tool arguments returned by the server."""

    def redacted(self, secrets: Collection[str]) -> Self:
        """Return this tool with no secret in its description or schema.

        Raises:
            MCPDiscoveryError: If a tool or schema name contains a secret. A
                changed name would change the call.
        """
        if any(
            secret in self.name for secret in secrets if secret
        ) or contains_secret_key(self.input_schema, secrets):
            raise MCPDiscoveryError("MCP tool schema contains a credential in a name.")

        return replace(
            self,
            description=cast(
                str | None, redact_known_secrets(self.description, secrets)
            ),
            input_schema=cast(
                dict[str, Any], redact_known_secrets(self.input_schema, secrets)
            ),
        )


@dataclass(frozen=True, slots=True)
class MCPCatalog:
    """Cached snapshot of filtered remote tools for one connection generation."""

    tools: tuple[MCPRemoteTool, ...]
    """Filtered and redacted remote tools in server-advertised order."""

    revision: int
    """Connection catalog revision observed when discovery began."""

    expires_at: float
    """Monotonic timestamp after which this catalog must be refreshed."""

    authorization_generation: int
    """Credential generation that authorized this catalog."""


@dataclass(frozen=True, slots=True)
class MCPAccessToken:
    """One short-lived bearer token supplied by the host application."""

    token: str = field(repr=False)
    """Opaque bearer token string; omitted from `repr`."""

    expires_at: datetime | None = None
    """Optional timezone-aware UTC expiry timestamp advertised by the provider."""

    scopes: tuple[str, ...] = ()
    """Optional OAuth scopes associated with this token."""

    def __post_init__(self) -> None:
        if not self.token:
            raise ValueError("MCP access token must not be empty.")
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise ValueError("MCP access token expiry must include a timezone.")

    @property
    def is_expired(self) -> bool:
        """Return whether the token has passed its advertised expiry."""
        return self.expires_at is not None and self.expires_at <= datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class MCPAuthorizationContext:
    """Opaque application identity used to isolate MCP connections.

    `key` is a stable, non-secret cache partition, such as a practitioner ID.
    `value` is passed back to the authorization provider and is never persisted;
    when shared across runs in one `MCPClientManager`, `value` must remain valid
    for the lifetime of pooled background listeners and shutdown hooks.
    """

    key: str
    """Stable non-secret isolation key for connection pooling."""

    value: object | None = field(default=None, repr=False, compare=False)
    """Opaque application context forwarded to `MCPAuthorizationProvider`."""

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("MCP authorization context key must not be empty.")


# Keep the server/provider type cycle lazy.
type _MCPServerRef = MCPServer


@runtime_checkable
class MCPAuthorizationProvider(Protocol):
    """Product-owned source of short-lived MCP access tokens."""

    async def get_access_token(
        self,
        server: _MCPServerRef,
        context: MCPAuthorizationContext,
    ) -> MCPAccessToken:
        """Return a current bearer token for one server and identity."""
        ...

    async def invalidate_access_token(
        self,
        server: _MCPServerRef,
        context: MCPAuthorizationContext,
        token: MCPAccessToken,
    ) -> None:
        """Invalidate a token rejected by the MCP server."""
        ...


@dataclass(frozen=True, slots=True)
class MCPStreamableHTTPTransport:
    """Configuration for a remote Streamable HTTP MCP server."""

    url: str
    """Absolute HTTP or HTTPS endpoint URL (HTTPS required by default)."""

    allow_insecure_http: bool = False
    """Permit plain `http://` URLs; enable only for local development."""

    connect_timeout_seconds: float = 30.0
    """Seconds to wait for TCP/TLS connection establishment."""

    read_timeout_seconds: float = 300.0
    """Seconds to wait for HTTP response stream reads."""

    def __post_init__(self) -> None:
        validate_http_url(self.url, self.allow_insecure_http)
        _require_positive_timeout(self.connect_timeout_seconds, "connect timeout")
        _require_positive_timeout(self.read_timeout_seconds, "read timeout")


@dataclass(frozen=True, slots=True)
class MCPStdioTransport:
    """Configuration for a local stdio MCP server process."""

    command: str
    """Executable name or path used to launch the MCP server subprocess."""

    args: tuple[str, ...] = ()
    """Command-line arguments passed to `command`."""

    env: Mapping[str, str] | None = None
    """Optional environment variable mapping for the child process."""

    cwd: str | None = None
    """Optional working directory for the child process."""

    def __post_init__(self) -> None:
        if not self.command.strip():
            raise ValueError("MCP stdio command must not be empty.")
        if self.env is not None:
            object.__setattr__(self, "env", MappingProxyType(dict(self.env)))


type MCPTransport = MCPStreamableHTTPTransport | MCPStdioTransport
"""Supported MCP client transport configuration union."""


@dataclass(frozen=True, slots=True)
class MCPToolFilter:
    """Include and exclude model-visible MCP tools by original tool name."""

    include: tuple[str, ...] = ("*",)
    """Glob patterns of original MCP tool names to expose."""

    exclude: tuple[str, ...] = ()
    """Glob patterns of original MCP tool names to suppress."""

    def allows(self, name: str) -> bool:
        """Return whether one original MCP tool name passes this filter."""
        included = any(fnmatchcase(name, pattern) for pattern in self.include)
        excluded = any(fnmatchcase(name, pattern) for pattern in self.exclude)
        return included and not excluded


@dataclass(frozen=True, slots=True)
class MCPResultPolicy:
    """Limits for MCP content returned to the model conversation."""

    max_content_blocks: int = 32
    """Maximum content blocks retained inline (must be at least 1)."""

    max_text_chars: int = 50 * 1024
    """Maximum rendered characters returned inline (must be at least 128)."""

    include_structured_content: bool = True
    """Whether to include `structuredContent` alongside content blocks."""

    def __post_init__(self) -> None:
        _require_int_at_least(self.max_content_blocks, "result max_content_blocks", 1)
        _require_int_at_least(self.max_text_chars, "result max_text_chars", 128)


@dataclass(frozen=True, slots=True)
class MCPServer:
    """One MCP server exposed to a harness agent."""

    name: str
    """Logical server name used as the visible tool name prefix."""

    transport: MCPTransport
    """Streamable HTTP or stdio transport configuration."""

    authorization: MCPAuthorizationProvider | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    """Optional product authorization provider (HTTP transport only)."""

    tools: MCPToolFilter = field(default_factory=MCPToolFilter)
    """Include/exclude glob filter applied to discovered remote tools."""

    result_policy: MCPResultPolicy = field(default_factory=MCPResultPolicy)
    """Size and block limits for model-facing tool outputs."""

    required: bool = True
    """Whether discovery failures fail the run instead of backing off."""

    connect_timeout_seconds: float = 30.0
    """Seconds allowed to establish and initialize one MCP connection."""

    discovery_timeout_seconds: float = 30.0
    """Seconds allowed for authorization preflight and full catalog paging."""

    tool_timeout_seconds: float = 120.0
    """Seconds allowed for one tool invocation and result storage."""

    catalog_ttl_seconds: float = 300.0
    """Maximum seconds a discovered catalog stays fresh without refresh."""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("MCP server name must not be empty.")
        if (
            isinstance(self.transport, MCPStdioTransport)
            and self.authorization is not None
        ):
            raise ValueError("MCP authorization is supported only for HTTP servers.")
        _require_positive_timeout(self.connect_timeout_seconds, "connection timeout")
        _require_positive_timeout(self.discovery_timeout_seconds, "discovery timeout")
        _require_positive_timeout(self.tool_timeout_seconds, "tool timeout")
        _require_positive_timeout(self.catalog_ttl_seconds, "catalog TTL")


def _require_int_at_least(value: object, label: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"MCP {label} must be at least {minimum}.")


def _require_positive_timeout(value: float, label: str) -> None:
    if isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"MCP {label} must be finite and greater than zero.")
