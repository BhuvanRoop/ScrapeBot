# React + Vite

This template provides a minimal setup to get React working in Vite with HMR and some ESLint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the ESLint configuration

If you are developing a production application, we recommend using TypeScript with type-aware lint rules enabled. Check out the [TS template](https://github.com/vitejs/vite/tree/main/packages/create-vite/template-react-ts) for information on how to integrate TypeScript and [`typescript-eslint`](https://typescript-eslint.io) in your project.

## PDF extraction: run the frontend and backend

Start the backend in one terminal:

```powershell
cd ../backend
py main.py
```

Start the frontend in a second terminal, from this directory:

```powershell
npm.cmd install
npm.cmd run dev
```

Open http://localhost:5173/upload. Choose up to five PDF reports (5 MB maximum per PDF)
and select **Upload & Extract**. Each PDF is sent to POST /upload as multipart form
data with the field name file. Successful reports display Variable, Inj, and Area;
failed reports show the server's error while successful results remain visible.

The backend URL defaults to http://localhost:3000. To change it, copy .env.example
to .env.local, update VITE_API_BASE_URL, and restart Vite. For a frontend hosted
at another origin, set the backend CORS_ORIGINS environment variable to a
comma-separated list of allowed frontend origins before starting the backend.
Uploads currently extract data and display it; they do not save it to PostgreSQL.

Run the API client checks with npm.cmd test and build with npm.cmd run build.
