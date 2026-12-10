# V2V Sentinel frontend

React 19 + TypeScript + Vite interface for the V2V Sentinel investigation agent.

## Development

From the repository root, start FastAPI on port 8000, then:

```bash
cd vehicle-ui
npm ci
npm run dev
```

Open http://localhost:5173. Vite proxies `/api` to port 8000.

## Production build

```bash
npm run build
```

The output is `dist/`. FastAPI serves it automatically when started from the repository root.

See the root `README.md` for environment variables, backend setup, tests, and Render deployment.
