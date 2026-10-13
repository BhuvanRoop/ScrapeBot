import dotenv from "dotenv";
dotenv.config();

import User from "../models/user.js";
import bcrypt from "bcrypt";
import jwt from "jsonwebtoken";

export async function registerAuth(req, res) {
  // const validatedData = regSchema.parse(req.body);
  const validatedData = req.body;

  const { code, password, name, adminPassword } = validatedData;
  if (!code || !password || !adminPassword || !name) {
    return res.status(401).json({
      message: "Employee code, name, password and admin password required",
    });
  }
  if (adminPassword != process.env.ADMIN_PASSWORD) {
    return res.status(401).json({ message: "Admin Password incorrect" });
  }
  const userDup = await User.findOne({ code });
  if (userDup) {
    // console.log("first3")
    // res.redirect("http://localhost:5173");
    return res.status(409).json({ message: "User already exists" });
  }
  try {
    // console.log("first4")
    const hashedPwd = await bcrypt.hash(password, 10);
    const user = new User({
      code,
      name,
      password: hashedPwd,
    });
    await user.save();
    console.log("User Registered");
    console.log(user);
    return res
      .status(201)
      .json({ message: "User Registered successfully,Login again", user });
  } catch (e) {
    console.log("Error", e);
    return res
      .status(500)
      .json({ message: "Error Registering", error: e.message });
  }
}

export async function loginAuth(req, res) {
  try {
    // const validatedData = authSchema.parse(req.body);
    const validatedData = req.body;

    const { code, password } = validatedData;
    if (!code || !password) {
      return res
        .status(401)
        .json({ message: "Employee code and password required" });
    }

    const user = await User.findOne({ code }).select("+password");
    if (!user) {
      return res.status(401).json({ message: "User not found" });
    }
    //
    const match = await bcrypt.compare(password, user.password);
    if (match) {
      const accessToken = jwt.sign(
        { code: user.code, name: user.name },
        process.env.ACCESS_TOKEN_SECRET,
        { expiresIn: "900s" },
      );
      const refreshToken = jwt.sign(
        { code: code },
        process.env.REFRESH_TOKEN_SECRET,
        { expiresIn: "1d" },
      );
      // save rtoken to db
      user.refreshToken = refreshToken;
      await user.save();
      const isProduction =
        process.env.NODE_ENV === "production" ||
        (process.env.FRONTEND_URL &&
          !process.env.FRONTEND_URL.includes("localhost"));
      res.cookie("jwt", refreshToken, {
        httpOnly: true,
        maxAge: 24 * 60 * 60 * 1000,
        sameSite: isProduction ? "none" : "lax",
        secure: isProduction,
      });
      res.json({ accessToken });
    } else {
      // res.redirect("http://localhost:5173");
      return res.status(401).json({ message: "Password incorrect" });
    }
  } catch (error) {
    console.error("Login error:", error);
    return res
      .status(500)
      .json({ message: "Internal server error", error: error.message });
  }
}
