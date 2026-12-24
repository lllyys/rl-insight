# RL-Insight MCP Server (Streamable HTTP)

Optional read-only `streamable-http` MCP server exposing `list_experiments`, `query_metrics`, and `query_traces` (hard 32 KiB UTF-8 JSON cap).

## Install

```bash
pip install "rl-insight[mcp]"
```

## Start & Security Constraints

- **Loopback default** (`127.0.0.1:18081/mcp`):
  ```bash
  rl-insight mcp --host 127.0.0.1 --port 18081 --auth-token "your-secret-token"
  ```
- **Non-loopback / LAN bind**: unconditionally requires `--auth-token` (Bearer auth, `401` on missing/invalid) and `--allowed-hosts` for non-loopback `Host` headers:
  ```bash
  rl-insight mcp --host 0.0.0.0 --port 18081 \
    --auth-token "your-secret-token" \
    --allowed-hosts "rl-insight.internal,10.0.0.5"
  ```

## Client Configuration

### Claude Code (`.mcp.json` or `~/.claude.json`)

```json
{
  "mcpServers": {
    "rl-insight": {
      "type": "http",
      "url": "http://127.0.0.1:18081/mcp",
      "headers": { "Authorization": "Bearer your-secret-token" }
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "rl-insight": {
      "url": "http://127.0.0.1:18081/mcp",
      "headers": { "Authorization": "Bearer your-secret-token" }
    }
  }
}
```

### T3 Code (`t3_mcp_server_update`)

```json
{
  "name": "rl-insight",
  "server": {
    "url": "http://127.0.0.1:18081/mcp",
    "headers": { "Authorization": "Bearer your-secret-token" }
  }
}
```
