import ratelimit from "../config/redisRatelimiter.js";

export default async function ratelimiter(req, res, next) {
  // Skip rate-limiting during automated tests
  if (process.env.NODE_ENV === "test") {
    return next();
  }

  try {
    const identifier = req.ip || "api";
    const { success } = await ratelimit.limit(identifier);

    if (!success) {
      return res.status(429).json({ message: "Too many requests, try later" });
    }

    next();
  } catch (e) {
    console.log("Rate limiter fallback (Redis unreachable):", e.message);
    // Graceful fallback: Allow request to proceed instead of returning 500
    next();
  }
}
