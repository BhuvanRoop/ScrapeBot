import express from "express";
import { verifyJWT } from "../middleware/verifyJWT.js";
import ratelimiter from "../middleware/rateLimiter.js";
import { createReport, deleteReport, getPrefillData, saveExtractedVariables } from "../controllers/reportControllers.js";

const router = express.Router();
router.use(ratelimiter);
router.use(verifyJWT);
router.get("/prefill/:id", getPrefillData);
router.post("/save", saveExtractedVariables);
router.post("/", createReport);
router.delete("/:id", deleteReport);

export default router;
