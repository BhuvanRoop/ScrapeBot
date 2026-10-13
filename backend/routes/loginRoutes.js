import express from "express";
import { loginAuth, registerAuth } from "../controllers/loginControllers.js";
import ratelimiter from "../middleware/rateLimiter.js";

const router = express.Router();
//
router.use(ratelimiter);
router.post("/auth/login", loginAuth);
router.post("/auth/register", registerAuth);

export default router;
