import express from "express";
import { handleRefreshToken } from "../controllers/refreshTokenControllers.js";
import ratelimiter from "../middleware/rateLimiter.js";

const router = express.Router();
router.use(ratelimiter);
router.get("/", handleRefreshToken);

export default router;
//
