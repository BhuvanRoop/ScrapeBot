import express from "express"
import dotenv from "dotenv";
dotenv.config();
import cors from "cors";

import connectDB from "./config/db.js";
import cookieParser from "cookie-parser";
import loginRoutes from "./routes/loginRoutes.js";
import logoutRoute from "./routes/logoutRoutes.js";
import ratelimiter from "./middleware/rateLimiter.js";
import refreshRoutes from "./routes/refreshRoutes.js"
import uploadRoutes from "./routes/uploadRoutes.js";
import reportRoutes from "./routes/reportRoutes.js";




const app = express();
const frontendUrl = `${process.env.FRONTEND_URL || ""}`;
const allowedOrigins = [
  frontendUrl.replace(/\/$/, ""),
  frontendUrl.replace(/\/?$/, "/"),
  "http://localhost:3000",
  "http://localhost:5173"
];

app.use(
  cors({
    credentials: true,
    origin: (origin, callback) => {
      if (!origin || allowedOrigins.includes(origin)) {
        callback(null, true);
      } else {
        console.log("Origin not allowed by CORS:", origin);
        callback(new Error("Not allowed by CORS"));
      }
    },
  }),
);
app.use(express.json());
app.use(cookieParser());
app.use(ratelimiter);

app.use("/login", loginRoutes);
app.use("/refresh", refreshRoutes);
app.use("/logout", logoutRoute);
app.use("/uploads", uploadRoutes);
app.use("/reports",reportRoutes)
app.get("/ping", (req, res) => {
  return res.status(200).json({ status: "ok", message: "pong" });
});

connectDB().then(async () => {
  const PORT = process.env.PORT || 3000;
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Listening on port ${PORT}`);
  });
//   await startAgenda();
});
