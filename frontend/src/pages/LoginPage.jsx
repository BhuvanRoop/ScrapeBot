import { useState } from "react";
import api from "../../axios";
import useAuth from "../../useAuth";
import { useNavigate, useLocation } from "react-router-dom";
// import { z } from "zod";
import toast from "react-hot-toast";
import {
  LogIn,
  UserPlus,
  Mail,
  Lock,
  ShieldCheck,
  ArrowRight,
} from "lucide-react";


const LoginPage = () => {
  const [isRegistering, setIsRegistering] = useState(false);
  const [code, setCode] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [adminPassword, setAdminPassword] = useState("");

  const [loading, setLoading] = useState(false);
  // const [token, setToken] = useState();
  const { setAccessToken } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const handleAuth = async (e) => {
    e.preventDefault();
    setLoading(true);
    //
    try {
      const data = isRegistering
        ? { code, password, name, adminPassword }
        : { code, password };
      // isRegistering ? regSchema.parse(data): authSchema.parse(data);
      const endpoint = isRegistering
        ? "login/auth/register"
        : "login/auth/login";
      const res = await api.post(endpoint, data);

      if (isRegistering) {
        toast.success("Account created! You can now log in.");
        setIsRegistering(false);
        setPassword("");
      } else {
        setAccessToken(res.data.accessToken);
        toast.success("Welcome back!");
        const from = location.state?.from
          ? `${location.state.from.pathname}${location.state.from.search || ""}`
          : "/";
        navigate(from, { replace: true });
      }
    } catch (err) {
      // if (err instanceof z.ZodError) {
      //   toast.error(err.errors[0].message);
      // } else {
      setAccessToken(null);
      const message =
        err.response?.data?.message ||
        (isRegistering ? "Registration failed" : "Login failed");
      toast.error(message);
      // }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="login-page fade-in">
      <div className="auth-container">
        <div className="auth-header">
          <img
            src="/logo.png"
            alt="Logo"
            className="navbar-logo"
            style={{ height: "80px", marginBottom: "1rem" }}
          />
          <h4 className="auth-header">Procurement and Payment Management System</h4>
        </div>

        <div className="card">
          <div className="auth-toggle">
            <button
              className={`auth-toggle-btn ${!isRegistering ? "active" : ""}`}
              onClick={() => setIsRegistering(false)}
            >
              <LogIn
                size={14}
                style={{ marginRight: "6px", verticalAlign: "middle" }}
              />
              Login
            </button>
            <button
              className={`auth-toggle-btn ${isRegistering ? "active" : ""}`}
              onClick={() => setIsRegistering(true)}
            >
              <UserPlus
                size={14}
                style={{ marginRight: "6px", verticalAlign: "middle" }}
              />
              Register
            </button>
          </div>

          <form onSubmit={handleAuth}>
            <div className="form-group">
              <label className="form-label"> Employee Code</label>
              <div style={{ position: "relative" }}>
                <Mail
                  size={18}
                  style={{
                    position: "absolute",
                    left: "12px",
                    top: "50%",
                    transform: "translateY(-50%)",
                    color: "var(--color-text-muted)",
                    opacity: 0.7,
                  }}
                />
                <input
                  type="text"
                  className="form-input"
                  // placeholder="name@company.com"
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  required
                  style={{ paddingLeft: "40px" }}
                />
              </div>
            </div>
            {isRegistering && (
              <div className="form-group">
                <label className="form-label">Employee Name</label>
                <div style={{ position: "relative" }}>
                  <UserPlus
                    size={18}
                    style={{
                      position: "absolute",
                      left: "12px",
                      top: "50%",
                      transform: "translateY(-50%)",
                      color: "var(--color-text-muted)",
                      opacity: 0.7,
                    }}
                  />
                  <input
                    type="text"
                    className="form-input"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    required
                    style={{ paddingLeft: "40px" }}
                  />
                </div>
              </div>
            )}

            <div
              className="form-group"
              style={{ marginBottom: "var(--space-xl)" }}
            >
              <label className="form-label">Password</label>
              <div style={{ position: "relative" }}>
                <Lock
                  size={18}
                  style={{
                    position: "absolute",
                    left: "12px",
                    top: "50%",
                    transform: "translateY(-50%)",
                    color: "var(--color-text-muted)",
                    opacity: 0.7,
                  }}
                />
                <input
                  type="password"
                  className="form-input"
                  // placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  style={{ paddingLeft: "40px" }}
                />
              </div>
              {isRegistering && (
                <p>Password must be at least 6 characters long</p>
              )}
            </div>
            {isRegistering && (
              <div
                className="form-group"
                style={{ marginBottom: "var(--space-xl)" }}
              >
                <label className="form-label">Admin Password</label>
                <div style={{ position: "relative" }}>
                  <Lock
                    size={18}
                    style={{
                      position: "absolute",
                      left: "12px",
                      top: "50%",
                      transform: "translateY(-50%)",
                      color: "var(--color-text-muted)",
                      opacity: 0.7,
                    }}
                  />
                  <input
                    type="password"
                    className="form-input"
                    // placeholder="••••••••"
                    value={adminPassword}
                    onChange={(e) => setAdminPassword(e.target.value)}
                    required
                    style={{ paddingLeft: "40px" }}
                  />
                </div>
                {/* <p>Password must be at least 6 characters long</p> */}
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary btn-lg"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading ? (
                <span className="animate-pulse">Processing...</span>
              ) : (
                <>
                  {isRegistering ? "Create Account" : "Sign In"}
                  <ArrowRight size={18} style={{ marginLeft: "8px" }} />
                </>
              )}
            </button>
          </form>

          {/* {!isRegistering && (
            <>
              <div className='login-divider'>
                <span>or</span>
              </div>

              <a
                href="http://localhost:3000/login/auth/google"
                className='btn btn-google'
                style={{
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: '#ffffff',
                  color: '#374151',
                  border: '1px solid #d1d5db',
                  fontWeight: '600',
                  boxShadow: 'var(--shadow-sm)',
                  transition: 'all 0.2s ease'
                }}
              >
                <GoogleIcon />
                <span>Continue with Google</span>
              </a>
            </>
          )} */}
        </div>
      </div>
    </div>
  );
};

export default LoginPage;
