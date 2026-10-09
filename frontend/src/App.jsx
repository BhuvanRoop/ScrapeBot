import { Route, Routes, Navigate } from "react-router-dom";
// import HomePage from "./pages/homePage.jsx";
import UploadPage from "./pages/uploadPage.jsx";
import Footer from "./components/Footer.jsx"

import "./index.css";

const App = () => {

  return (
    <>
    <div className="app-container">
      {/* <Routes>
        <Route path="/login" element={<LoginPage />} />

        <Route
          path="/"
          element={
            <ProtectedRoute>
              <HomePage />
            </ProtectedRoute>
          }
        />
      </Routes> */}
      <Routes>
        <Route path="/" element={<Navigate to="/upload" replace />} />

        <Route
          path="/upload"
          element={
            // <ProtectedRoute>
              <UploadPage />
            // </ProtectedRoute>
          }
        />
      </Routes>
    </div>
            <Footer/>

    </>
  )
}

export default App
