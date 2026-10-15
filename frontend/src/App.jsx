import { Route, Routes, Navigate } from "react-router-dom";
// import HomePage from "./pages/homePage.jsx";
import UploadPage from "./pages/uploadPage.jsx";
import Footer from "./components/Footer.jsx"
import LoginPage from "./pages/LoginPage.jsx";
import "./index.css";
import ProtectedRoute from "./components/ProtectedRoute.jsx";
import CreateReport from "./pages/createReport.jsx";
import AllReports from "./pages/allReports.jsx";
const App = () => {

  return (
    <>

    <div className="app-container">
      <Routes>
        <Route path="/login" element={<LoginPage />} />

        <Route path="/" element={<Navigate to="/upload" replace />} />

        <Route
          path="/upload"
          element={
            <ProtectedRoute>
              <UploadPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/create"
          element={
            <ProtectedRoute>
              <CreateReport />
            </ProtectedRoute>
          }
        />
        <Route path="/reports" element={<ProtectedRoute><AllReports /></ProtectedRoute>} />
        <Route path="*" element={<Navigate to="/upload" replace />} />
      </Routes>
      


    </div>
     <Footer/>

    </>
  )
}

export default App
