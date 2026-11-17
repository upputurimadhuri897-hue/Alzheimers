
import React from "react";
import { Brain, Activity } from "lucide-react";

function Navbar() {
  return (
    <nav className="navbar">
      <div className="brand">
        <Brain size={35} />
        <div>
          <h2>NeuroDetect AI</h2>
          <p>Alzheimer's Research System</p>
        </div>
      </div>

      <div className="nav-status">
        <Activity size={18} />
        AI Research Dashboard
      </div>
    </nav>
  );
}

export default Navbar;
