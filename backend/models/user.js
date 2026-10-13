import mongoose from "mongoose";

const userSchema = new mongoose.Schema({
  code: { type: String, required: true, unique: true },
  name: { type: String, required: true },
  password: { type: String, required: false, select: false },
  refreshToken: { type: String, select: false },
});

const User = mongoose.model("User", userSchema);

export default User;
