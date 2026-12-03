import express from "express";
import { verifyJWT } from "../middleware/verifyJWT.js";
import ratelimiter from "../middleware/rateLimiter.js";
import { createReport, deleteReport, getPrefillData, saveExtractedVariables } from "../controllers/reportControllers.js";
import {getAllReports,getReportSuggestions,exportReportsPdf,exportReportsExcel} from "../controllers/reportCollectionControllers.js";
import {getSavedReport,updateSavedReport} from "../controllers/reportEditControllers.js";

const router = express.Router();
router.use(ratelimiter);
router.use(verifyJWT);
router.get("/", getAllReports);
router.get("/suggestions", getReportSuggestions);
router.get("/export/pdf", exportReportsPdf);
router.get("/export/excel", exportReportsExcel);
router.get("/prefill/:id", getPrefillData);
router.post("/save", saveExtractedVariables);
router.post("/", createReport);
router.get("/:id", getSavedReport);
router.put("/:id", updateSavedReport);
router.delete("/:id", deleteReport);

export default router;
