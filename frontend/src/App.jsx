import React from 'react';
import { BrowserRouter, Routes, Route, NavLink, useLocation } from 'react-router-dom';
import { LayoutDashboard, LineChart, Activity, Briefcase } from 'lucide-react';
import { motion } from 'framer-motion';

// Pages placeholders
import Dashboard from './pages/Dashboard';
import Predictor from './pages/Predictor';
import Historical from './pages/Historical';

const Sidebar = () => {
  const location = useLocation();

  const links = [
    { to: "/", icon: <LayoutDashboard size={20} />, label: "Dashboard" },
    { to: "/predict", icon: <Activity size={20} />, label: "Live Predictor" },
    { to: "/historical", icon: <LineChart size={20} />, label: "Historical Data" }
  ];

  return (
    <div className="sidebar" style={{ padding: '2rem 1rem' }}>
      <div className="flex items-center gap-2 mb-8" style={{ padding: '0 1rem' }}>
        <div style={{ width: 40, height: 40, borderRadius: '10px', background: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: 'var(--shadow-glow)' }}>
          <Activity color="#fff" size={24} />
        </div>
        <h2 style={{ fontSize: '1.25rem', fontWeight: 700, margin: 0, color: '#fff' }}>Gain<span style={{ color: 'var(--text-secondary)' }}>Estimator</span></h2>
      </div>

      <nav style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
        {links.map((link) => {
          const isActive = location.pathname === link.to;
          return (
            <NavLink 
              key={link.to} 
              to={link.to} 
              style={{
                display: 'flex', alignItems: 'center', gap: '1rem', padding: '0.75rem 1rem',
                borderRadius: '0.5rem', color: isActive ? '#fff' : 'var(--text-secondary)',
                background: isActive ? 'rgba(59, 130, 246, 0.15)' : 'transparent',
                borderLeft: isActive ? '3px solid var(--accent-primary)' : '3px solid transparent',
                textDecoration: 'none', transition: 'all 0.2s', fontWeight: 500, fontFamily: 'Outfit'
              }}
            >
              <div style={{ color: isActive ? 'var(--accent-primary)' : 'var(--text-secondary)' }}>
                {link.icon}
              </div>
              {link.label}
            </NavLink>
          );
        })}
      </nav>
      
      <div style={{ marginTop: 'auto', padding: '1.5rem', background: 'rgba(255,255,255,0.02)', borderRadius: '1rem', border: '1px solid var(--border-subtle)' }}>
        <p className="text-xs text-secondary mb-2" style={{ fontFamily: 'Outfit', fontWeight: 600 }}>SYSTEM STATUS</p>
        <div className="flex items-center gap-2">
          <div style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--accent-secondary)', boxShadow: 'var(--shadow-glow-success)' }}></div>
          <span className="text-sm font-medium">Models Active</span>
        </div>
      </div>
    </div>
  );
};

const PageWrapper = ({ children, title, subtitle }) => {
  return (
    <motion.div 
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      style={{ width: '100%' }}
    >
      <div className="header">
        <h1 className="title">{title}</h1>
        <p className="subtitle">{subtitle}</p>
      </div>
      {children}
    </motion.div>
  );
};

function App() {
  return (
    <BrowserRouter>
      <div className="app-container">
        <Sidebar />
        <main className="main-content">
          <Routes>
            <Route path="/" element={<PageWrapper title="Market Real-time Dashboard" subtitle="Overview of Indian IPO performance and model statistics"><Dashboard /></PageWrapper>} />
            <Route path="/predict" element={<PageWrapper title="Prediction Engine" subtitle="Evaluate upcoming IPOs using dual XGBoost pipelines"><Predictor /></PageWrapper>} />
            <Route path="/historical" element={<PageWrapper title="Historical Deep Dive" subtitle="Browse, filter, and inspect past IPOs and their listing returns"><Historical /></PageWrapper>} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

export default App;
