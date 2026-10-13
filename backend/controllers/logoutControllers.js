import dotenv from "dotenv";
dotenv.config();

import jwt from "jsonwebtoken";
import User from "../models/user.js";
//
// Also delete AT on frontend
export async function handleLogout(req, res) {
  const cookies = req.cookies;
  if (!cookies?.jwt) return res.sendStatus(204);
  // console.log(cookies.jwt);
  const refreshToken = cookies.jwt;
  // console.log(refreshToken);
  const user = await User.findOne({ refreshToken });
  const isProduction =
    process.env.NODE_ENV === "production" ||
    (process.env.FRONTEND_URL &&
      !process.env.FRONTEND_URL.includes("localhost"));
  if (!user) {
    res.clearCookie("jwt", {
      httpOnly: true,
      sameSite: isProduction ? "none" : "lax",
      secure: isProduction,
    });
    return res.sendStatus(204);
  }

  user.refreshToken = "";
  await user.save();
  res.clearCookie("jwt", {
    httpOnly: true,
    sameSite: isProduction ? "none" : "lax",
    secure: isProduction,
  });
  res.sendStatus(204);
  //   res.clearCookie('jwt',{httpOnly:true}); secure:true-serves only on HTMLOptionsCollection,after deployment
}
