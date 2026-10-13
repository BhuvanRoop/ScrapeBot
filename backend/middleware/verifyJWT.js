import dotenv from "dotenv";
dotenv.config();
import jwt from "jsonwebtoken";

export const verifyJWT = (req, res, next) => {
  const authHeader = req.headers["authorization"];
  if (!authHeader)
    return res.status(401).json({ message: "User unauthorized" });
  //   console.log(authHeader);
  const token = authHeader.split(" ")[1];
  jwt.verify(token, process.env.ACCESS_TOKEN_SECRET, (err, decoded) => {
    if (err) return res.status(403).json({ message: "User unauthorized" });
    req.user = decoded.code;
    req.userName = decoded.name;
    next();
  });
};
//
