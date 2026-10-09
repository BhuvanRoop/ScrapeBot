import React from "react";

const Footer = () => {
  const currentYear = new Date().getFullYear();

  return (
    <footer className="footer">
      © {currentYear} Concresco Pharma Technologies | Developed by Bhuvanroop
      Irukulla
    </footer>
  );
};
//
export default Footer;
