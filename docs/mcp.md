# RL-Insight MCP Server (Streamable HTTP)

RL-Insight provides an optional, read-only `streamable-http` MCP server exposing three tools:

- `list_experiments`
- `query_metrics`
- `query_traces`

## Install Optional Dependency

```bash
pip install "rl-insight[mcp]"
```

## Start the MCP Server

Loopback only (default):

```bash
rl-insight mcp --host 127.0.0.1 --port 18081 --auth-token "your-secret-token"
```

Non-loopback / LAN bind (requires `--auth-token` and explicit `--allowed-hosts` for non-loopback `Host` headers):

```bash
rl-insight mcp \
  --host 0.0.0.0 \
  --port 18081 \
  --auth-token "your-secret-token" \
  --allowed-hosts "rl-insight.internal,10.0.0.5"
```

## Client Configuration Examples

### Claude Code

Add to `.mcp.json` (project root) or `~/.claude.json`:

```json
{
  "mcpServers": {
    "rl-insight": {
      "type": "http",
      "url": "http://127.0.0.1:18081/mcp",
      "headers": {
        "Authorization": "Bearer your-secret-token"
      }
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "rl-insight": {
      "url": "http://127.0.0.1:18081/mcp",
      "headers": {
        "Authorization": "Bearer your-secret-token"
      }
    }
  }
}
```

### T3 Code

Register via T3 Code MCP server settings (`streamable-http` / `http`):

```json
{
  "name": "rl-insight",
  "transport": "streamable-http",
  "url": "http://127.0.0.1:18081/mcp",
  "headers": {
    "Authorization": "Bearer your-secret-token"
  }
}
```
