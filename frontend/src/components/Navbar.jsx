import { Link, useNavigate } from "react-router-dom";
import { LogOut, Home, FileText } from "lucide-react";
import useAuth from "../../useAuth";
import api from "../../axios";
import toast from "react-hot-toast";

const Navbar = () => {
  const { setAccessToken } = useAuth();
  const navigate = useNavigate();

  const handleLogout = async () => {
    try { 
      await api.post("/logout");
      setAccessToken(null);
      toast.success("Logged out successfully");
      navigate("/");
    } catch (err) {
      console.error("Logout failed", err);
      toast.error("Error during logout");
      setAccessToken(null);
      navigate("/");
    }
  };

  return (
    <header className="navbar">
      <div className="navbar-content"style={{ display: "flex", justifyContent:"space-between", gap: 12 }}>
        <Link to="/" className="navbar-brand">
          <img src="/logo.png" alt="Logo" className="navbar-logo" />
        </Link>
        <span className="navbar-title">Dissolution Report Management System</span>

        {/* {accessToken && ( */}
          <nav style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <Link
              to="/"
              className="btn btn-ghost"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                fontSize: 13,
                padding: "6px 14px",
                fontWeight: 600
              }}
            >
              <Home size={16} />
              Home
            </Link>
            <Link to="/reports" className="btn btn-ghost" style={{display:"flex",alignItems:"center",gap:6,fontSize:13,padding:"6px 14px",fontWeight:600}}>
              <FileText size={16} /> Reports
            </Link>
            <button onClick={handleLogout} className="logout-btn">
              <LogOut size={16} />
              <span>Logout</span>
            </button>
          </nav>
        {/* )} */}
      </div>
    </header>
  );
};

export default Navbar;
