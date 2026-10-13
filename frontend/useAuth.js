import { useContext } from "react";
import { AuthContext } from "./src/context/AuthContext";

export default function useAuth() {
  return useContext(AuthContext);
}
//
