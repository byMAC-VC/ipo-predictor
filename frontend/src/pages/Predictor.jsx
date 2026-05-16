import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { motion } from 'framer-motion';
import { Target, AlertCircle, Settings2, BarChart2, Activity } from 'lucide-react';

// Smart number input that avoids the "050" prefix bug
const NumberInput = ({ name, value, onChange, step, label, ...props }) => {
  const [displayValue, setDisplayValue] = useState(String(value));

  useEffect(() => {
    setDisplayValue(String(value));
  }, [value]);

  const handleChange = (e) => {
    const raw = e.target.value;
    setDisplayValue(raw);

    // Allow empty field while typing
    if (raw === '' || raw === '-' || raw === '.') return;

    const parsed = parseFloat(raw);
    if (!isNaN(parsed)) {
      onChange({ target: { name, value: parsed } });
    }
  };

  const handleBlur = () => {
    // On blur, normalize the display
    const parsed = parseFloat(displayValue);
    if (isNaN(parsed) || displayValue === '') {
      setDisplayValue('0');
      onChange({ target: { name, value: 0 } });
    } else {
      setDisplayValue(String(parsed)); // removes leading zeros
      onChange({ target: { name, value: parsed } });
    }
  };

  return (
    <div className="form-group">
      {label && <label className="form-label">{label}</label>}
      <input
        type="text"
        inputMode="decimal"
        name={name}
        value={displayValue}
        onChange={handleChange}
        onBlur={handleBlur}
        onFocus={(e) => e.target.select()}
        className="form-input"
        {...props}
      />
    </div>
  );
};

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

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: ['sector', 'model_variant'].includes(name) ? value : (typeof value === 'number' ? value : parseFloat(value) || 0)
    }));
  };

  const handleSubmit = (e) => {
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
        className="glass-panel" style={{ width: '400px', padding: '1.5rem', flexShrink: 0 }}
      >
        <div className="flex items-center gap-2 mb-6">
          <Settings2 className="text-primary" />
          <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>IPO Parameters</h3>
        </div>
        
        <form onSubmit={handleSubmit}>
          <div className="flex-col gap-4">
            <h4 className="text-secondary text-sm font-bold uppercase mb-2">Company & Issue</h4>
            <div className="grid grid-cols-2 gap-4">
              <NumberInput name="issue_price" value={formData.issue_price} onChange={handleChange} label="Issue Price (₹)" required />
              <NumberInput name="issue_size_cr" value={formData.issue_size_cr} onChange={handleChange} label="Issue Size (Cr)" required />
            </div>

            <div className="form-group">
              <label className="form-label">Sector</label>
              <select name="sector" value={formData.sector} onChange={handleChange} className="form-input" style={{ background: 'rgba(0,0,0,0.5)' }}>
                {['Technology', 'Financial Services', 'Banking', 'Pharma', 'Healthcare', 'Auto', 'FMCG', 'Metal', 'Realty', 'Energy', 'Insurance', 'Infrastructure', 'Chemicals', 'Retail', 'Logistics', 'Consumer Goods'].map(s => <option key={s} value={s}>{s}</option>)}
              </select>
            </div>

            <h4 className="text-secondary text-sm font-bold uppercase mb-2 mt-4">Demand Metrics</h4>
            <div className="grid grid-cols-2 gap-4">
              <NumberInput name="qib_subscription_x" value={formData.qib_subscription_x} onChange={handleChange} label="QIB Sub (x)" />
              <NumberInput name="hni_subscription_x" value={formData.hni_subscription_x} onChange={handleChange} label="HNI Sub (x)" />
              <NumberInput name="retail_subscription_x" value={formData.retail_subscription_x} onChange={handleChange} label="Retail Sub (x)" />
              <NumberInput name="total_subscription_x" value={formData.total_subscription_x} onChange={handleChange} label="Total Sub (x)" />
            </div>

            <h4 className="text-secondary text-sm font-bold uppercase mb-2 mt-4">Market Intel</h4>
            <div className="grid grid-cols-2 gap-4">
              <NumberInput name="gmp_rupees" value={formData.gmp_rupees} onChange={handleChange} label="Live GMP (₹)" />
              <NumberInput name="india_vix_level" value={formData.india_vix_level} onChange={handleChange} label="VIX Level" />
            </div>
            
            <NumberInput name="nifty50_30d_return" value={formData.nifty50_30d_return} onChange={handleChange} label="Nifty 30d Return (%)" />
            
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
            
            {/* SHAP Feature Importance — show top features from explanation */}
            <div className="glass-panel" style={{ padding: '1.5rem' }}>
              <h3 className="font-bold text-lg mb-4 text-left">Feature Interpretability (SHAP)</h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {(result.explanation?.positive_factors || []).concat(result.explanation?.negative_factors || [])
                  .sort((a, b) => Math.abs(b.impact || 0) - Math.abs(a.impact || 0))
                  .slice(0, 10)
                  .map((f, i) => {
                    const maxImpact = Math.max(
                      ...((result.explanation?.positive_factors || []).concat(result.explanation?.negative_factors || []))
                        .map(x => Math.abs(x.impact || 1))
                    );
                    const pct = Math.min(100, (Math.abs(f.impact || 0) / maxImpact) * 100);
                    const isPositive = (f.impact || 0) > 0;
                    return (
                      <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                        <span className="text-sm text-secondary" style={{ width: '200px', flexShrink: 0, textAlign: 'right', fontFamily: 'monospace' }}>
                          {f.feature || f.description?.split(' ')[0] || `Feature ${i+1}`}
                        </span>
                        <div style={{ flex: 1, height: '24px', background: 'rgba(255,255,255,0.03)', borderRadius: '4px', overflow: 'hidden', position: 'relative' }}>
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${pct}%` }}
                            transition={{ duration: 0.6, delay: i * 0.05 }}
                            style={{
                              height: '100%',
                              background: isPositive
                                ? 'linear-gradient(90deg, rgba(16,185,129,0.3), rgba(16,185,129,0.7))'
                                : 'linear-gradient(90deg, rgba(239,68,68,0.3), rgba(239,68,68,0.7))',
                              borderRadius: '4px'
                            }}
                          />
                        </div>
                        <span className={`text-sm font-mono font-bold ${isPositive ? 'text-green' : 'text-red'}`} style={{ width: '60px' }}>
                          {isPositive ? '+' : ''}{(f.impact || 0).toFixed(1)}
                        </span>
                      </div>
                    );
                  })}
                {(!result.explanation?.positive_factors?.length && !result.explanation?.negative_factors?.length) && (
                  <p className="text-secondary text-center" style={{ padding: '2rem' }}>Run a prediction to see feature importance breakdown</p>
                )}
              </div>
            </div>
          </motion.div>
        ) : (
          <div className="glass-panel flex-1 flex items-center justify-center" style={{ minHeight: '600px' }}>
            <div className="text-center mt-20">
              <div style={{ width: 80, height: 80, margin: '0 auto 1.5rem', borderRadius: '50%', background: 'rgba(59,130,246,0.1)', display: 'flex', alignItems: 'center', justifyContent: 'center', border: '2px solid rgba(59,130,246,0.2)' }}>
                <Activity size={36} style={{ color: 'var(--accent-primary)', opacity: 0.6 }} />
              </div>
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
