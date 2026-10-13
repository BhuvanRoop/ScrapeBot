import dotenv from "dotenv";
dotenv.config();
import jwt from "jsonwebtoken";
import User from "../models/user.js";

export async function handleRefreshToken(req, res) {
  const cookies = req.cookies;
  if (!cookies?.jwt) {
    return res.sendStatus(401);
  }

  const refreshToken = cookies.jwt;
  const user = await User.findOne({ refreshToken });
  // console.log(user)
  //
  if (!user) {
    // res.redirect("http://localhost:5173");
    // console.log("Error", e);
    return res.status(401).json({ message: "User not found" });
  }
  jwt.verify(refreshToken, process.env.REFRESH_TOKEN_SECRET, (err, decoded) => {
    if (err || user.code != decoded.code) return res.sendStatus(403);
    const accessToken = jwt.sign(
      { code: decoded.code, name: user.name },
      process.env.ACCESS_TOKEN_SECRET,
      { expiresIn: "900s" },
    );
    res.json({ accessToken });
  });
}
//
