// import dotenv from "dotenv";

import dotenv from "dotenv";
dotenv.config();

dotenv.config();
import { Ratelimit } from "@upstash/ratelimit";
import { Redis } from "@upstash/redis";
//
const redis = new Redis({
  url: process.env.UPSTASH_REDIS_REST_URL,
  token: process.env.UPSTASH_REDIS_REST_TOKEN,
});
//
const ratelimit = new Ratelimit({
  redis: Redis.fromEnv(),
  limiter: Ratelimit.slidingWindow(50, "1 s"),
  analytics: true,
});
export default ratelimit;
