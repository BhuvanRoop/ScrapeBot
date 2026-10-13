import express from "express";

import { uploadFiles} from "../controllers/uploadControllers.js";
import { verifyJWT } from "../middleware/verifyJWT.js";
import ratelimiter from "../middleware/rateLimiter.js";
import multer from "multer";

const storage = multer.memoryStorage();
const upload = multer({
    storage: storage,
    limits: { fileSize: 10 * 1024 * 1024 } // 10MB file size boundary
});

const router = express.Router();
router.use(ratelimiter);

router.use(verifyJWT);
// router.get("/all", paginationResults(Quotation), getFiles);
router.post("/", upload.array('variables',1), uploadFiles);

export default router;

