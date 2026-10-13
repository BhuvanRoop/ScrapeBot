import { useEffect, useState } from "react";
import { Navigate, useLocation } from "react-router-dom";
import useAuth from "../../useAuth";
import api from "../../axios";

const ProtectedRoute = ({ children }) => {
  const { accessToken, setAccessToken } = useAuth();
  const [loading, setLoading] = useState(!accessToken);
  const location = useLocation();

  useEffect(() => {
    let isMounted = true;
    //
    const silentRefresh = async () => {
      if (!accessToken) {
        try {
          const res = await api.get("/refresh");
          if (isMounted) {
            setAccessToken(res.data.accessToken);
          }
        } catch (err) {
          console.error("Silent refresh failed", err);
        } finally {
          if (isMounted) {
            setLoading(false);
          }
        }
      }
    };

    silentRefresh();

    return () => {
      isMounted = false;
    };
  }, [accessToken, setAccessToken]);

  if (loading) {
    return (
      <div className="loading-container">
        <div className="loading-spinner"></div>
        <p className="loading-text">Restoring session...</p>
      </div>
    );
  }

  if (!accessToken) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  return children;
};

export default ProtectedRoute;
