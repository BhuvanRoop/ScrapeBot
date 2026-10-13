import express from "express";
import { handleLogout } from "../controllers/logoutControllers.js";
import ratelimiter from "../middleware/rateLimiter.js";

const router = express.Router();
router.use(ratelimiter);
router.post("/", handleLogout);
// router.get("/", handleLogout);

export default router;
//
