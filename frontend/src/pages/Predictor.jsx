import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { motion } from 'framer-motion';
import { Target, AlertCircle, Settings2, BarChart2, Activity } from 'lucide-react';

const Predictor = () => {
  const [formData, setFormData] = useState({
    issue_price: 500,
    issue_size_cr: 1000,
    lot_size: 30,
    total_subscription_x: 15.0,
    qib_subscription_x: 25.0,
    hni_subscription_x: 30.0,
    retail_subscription_x: 5.0,
    gmp_rupees: 50,
    sector: 'Technology',
    nifty50_30d_return: 2.5,
    india_vix_level: 15.0,
    macro_event_score: 0,
    model_variant: 'auto'
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [marketData, setMarketData] = useState([]);

  useEffect(() => {
    // Fetch macro events to populate dropdown
    axios.get('/api/macro-events').then(res => {
      if (res.data) setMarketData(res.data);
    }).catch(() => {});
  }, []);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: ['sector', 'model_variant'].includes(name) ? value : parseFloat(value) || 0
    }));
  };

  const calculateDynamicGMP = (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    
    axios.post('/api/predict', formData)
      .then(res => {
        setResult(res.data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.response?.data?.error || 'An error occurred');
        setLoading(false);
      });
  };

  return (
    <div className="flex gap-6">
      {/* Form Sidebar */}
      <motion.div 
        initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.4 }}
        className="glass-panel" style={{ width: '400px', padding: '1.5rem' }}
      >
        <div className="flex items-center gap-2 mb-6">
          <Settings2 className="text-primary" />
          <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>IPO Parameters</h3>
        </div>
        
        <form onSubmit={calculateDynamicGMP}>
          <div className="flex-col gap-4">
            <h4 className="text-secondary text-sm font-bold uppercase mb-2">Company & Issue</h4>
            <div className="grid grid-cols-2 gap-4">
              <div className="form-group">
                <label className="form-label">Issue Price (₹)</label>
                <input type="number" name="issue_price" value={formData.issue_price} onChange={handleChange} className="form-input" required />
              </div>
              <div className="form-group">
                <label className="form-label">Issue Size (Cr)</label>
                <input type="number" name="issue_size_cr" value={formData.issue_size_cr} onChange={handleChange} className="form-input" required />
              </div>
            </div>

            <div className="form-group">
              <label className="form-label">Sector</label>
              <select name="sector" value={formData.sector} onChange={handleChange} className="form-input" style={{ background: 'rgba(0,0,0,0.5)' }}>
                {['Technology', 'Financial Services', 'Banking', 'Pharma', 'Auto', 'FMCG', 'Metal', 'Realty'].map(s => <option key={s} value={s}>{s}</option>)}
              </select>
            </div>

            <h4 className="text-secondary text-sm font-bold uppercase mb-2 mt-4">Demand Metrics</h4>
            <div className="grid grid-cols-2 gap-4">
              <div className="form-group">
                <label className="form-label">QIB Sub (x)</label>
                <input type="number" step="0.1" name="qib_subscription_x" value={formData.qib_subscription_x} onChange={handleChange} className="form-input" />
              </div>
              <div className="form-group">
                <label className="form-label">HNI Sub (x)</label>
                <input type="number" step="0.1" name="hni_subscription_x" value={formData.hni_subscription_x} onChange={handleChange} className="form-input" />
              </div>
              <div className="form-group">
                <label className="form-label">Retail Sub (x)</label>
                <input type="number" step="0.1" name="retail_subscription_x" value={formData.retail_subscription_x} onChange={handleChange} className="form-input" />
              </div>
              <div className="form-group">
                <label className="form-label">Total Sub (x)</label>
                <input type="number" step="0.1" name="total_subscription_x" value={formData.total_subscription_x} onChange={handleChange} className="form-input" />
              </div>
            </div>

            <h4 className="text-secondary text-sm font-bold uppercase mb-2 mt-4">Market Intel</h4>
            <div className="grid grid-cols-2 gap-4">
              <div className="form-group">
                <label className="form-label">Live GMP (₹)</label>
                <input type="number" name="gmp_rupees" value={formData.gmp_rupees} onChange={handleChange} className="form-input" />
              </div>
              <div className="form-group">
                <label className="form-label">VIX Level</label>
                <input type="number" step="0.1" name="india_vix_level" value={formData.india_vix_level} onChange={handleChange} className="form-input" />
              </div>
            </div>
            
            <div className="form-group">
              <label className="form-label">Nifty 30d Return (%)</label>
              <input type="number" step="0.1" name="nifty50_30d_return" value={formData.nifty50_30d_return} onChange={handleChange} className="form-input" />
            </div>
            
            <div className="form-group">
              <label className="form-label">Model Selection</label>
              <select name="model_variant" value={formData.model_variant} onChange={handleChange} className="form-input" style={{ background: 'rgba(0,0,0,0.5)' }}>
                <option value="auto">Auto (Uses GMP if available)</option>
                <option value="full">Full Model (GMP Required)</option>
                <option value="basic">Basic Model (No GMP)</option>
              </select>
            </div>

            <button type="submit" className="btn btn-primary w-full mt-4" disabled={loading}>
              {loading ? 'Running Inference...' : <><Target size={18}/> Predict Listing Return</>}
            </button>
          </div>
        </form>
      </motion.div>

      {/* Results View */}
      <div className="flex-1 flex-col gap-6" style={{ display: 'flex' }}>
        {error && (
          <div className="glass-panel" style={{ padding: '1rem', borderLeft: '4px solid var(--accent-danger)' }}>
            <div className="flex items-center gap-2 text-primary">
              <AlertCircle className="text-red" />
              <p>{error}</p>
            </div>
          </div>
        )}

        {result ? (
          <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="flex-col gap-6" style={{ display: 'flex' }}>
            {/* Top Cards */}
            <div className="grid grid-cols-3 gap-6">
              <div className="glass-panel" style={{ padding: '2rem', textAlign: 'center' }}>
                <p className="text-secondary font-medium mb-1">Predicted Gain</p>
                <h2 className={`title ${result.predicted_return_pct > 0 ? 'text-green' : 'text-red'}`} style={{ fontSize: '3rem', margin: 0 }}>
                  {result.predicted_return_pct > 0 ? '+' : ''}{result.predicted_return_pct}%
                </h2>
                <div className="badge mt-2" style={{ background: 'rgba(255,255,255,0.05)' }}>
                  Est. Listing Price: ₹{(formData.issue_price * (1 + result.predicted_return_pct/100)).toFixed(2)}
                </div>
              </div>
              
              <div className="glass-panel" style={{ padding: '2rem' }}>
                <p className="text-secondary font-medium mb-1">Recommendation</p>
                <h3 className="text-2xl font-bold mb-2 pt-1 uppercase" style={{ color: result.recommendation?.action?.includes('STRONG') ? 'var(--accent-secondary)' : result.recommendation?.action?.includes('AVOID') ? 'var(--accent-danger)' : 'var(--accent-primary)' }}>
                  {result.recommendation?.action}
                </h3>
                <div className="text-sm text-tertiary">
                  Confidence Band: {result.confidence_band_low}% to {result.confidence_band_high}%
                </div>
              </div>
              
              <div className="glass-panel" style={{ padding: '2rem' }}>
                <p className="text-secondary font-medium mb-1">Algorithm Used</p>
                <div className="flex items-center gap-2 mb-2 pt-1">
                  <BarChart2 className="text-primary" />
                  <h3 className="text-xl font-bold">XGBoost {result.model_used}</h3>
                </div>
                <div className="text-sm text-tertiary mt-2">
                  <p>Risk Score: {result.recommendation?.risk}</p>
                </div>
              </div>
            </div>

            {/* AI Explanation Text */}
            <div className="glass-panel" style={{ padding: '1.5rem' }}>
              <h3 className="font-bold text-lg mb-4 flex items-center gap-2"><Activity size={20}/> AI Analysis</h3>
              <ul className="text-secondary" style={{ paddingLeft: '1.5rem', display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {result.explanation?.positive_factors?.map((exp, i) => (
                  <li key={`pos-${i}`}><span className="text-green uppercase font-bold text-xs mr-2">BULLISH</span> {exp.description}</li>
                ))}
                {result.explanation?.negative_factors?.map((exp, i) => (
                  <li key={`neg-${i}`}><span className="text-red uppercase font-bold text-xs mr-2">BEARISH</span> {exp.description}</li>
                ))}
              </ul>
            </div>
            
            {/* SHAP Waterfall Chart would go here, fetching the generated image from backend */}
            <div className="glass-panel" style={{ padding: '1.5rem', textAlign: 'center' }}>
              <h3 className="font-bold text-lg mb-4 text-left">Feature Interpretability (SHAP)</h3>
              <div style={{ height: '300px', background: 'rgba(0,0,0,0.3)', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <p className="text-secondary tracking-widest uppercase">SHAP Waterfall Visualizer Processing...</p>
              </div>
            </div>
          </motion.div>
        ) : (
          <div className="glass-panel flex-1 flex items-center justify-center" style={{ minHeight: '600px' }}>
            <div className="text-center mt-20">
              <img src="https://upload.wikimedia.org/wikipedia/commons/1/14/GHS-pictogram-silhouette.svg" alt="Wait" width={100} style={{ opacity: 0.1, margin: '0 auto 1rem' }} />
              <h3 className="text-xl font-bold mb-2">Awaiting Parameters</h3>
              <p className="text-secondary max-w-sm">Enter the grey market premium, subscription data, and market metrics to generate an AI prediction.</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default Predictor;
