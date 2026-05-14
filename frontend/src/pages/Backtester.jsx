import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { motion } from 'framer-motion';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Briefcase, Zap, AlertTriangle } from 'lucide-react';

const Backtester = () => {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchBacktest = async () => {
      try {
        const res = await axios.get('/api/backtest');
        if (res.data && res.data.comparison) {
          setData(res.data.comparison);
        }
      } catch (err) {
        console.error("No backtest data", err);
      }
      setLoading(false);
    };
    fetchBacktest();
  }, []);

  if (loading) return <div className="text-center p-8 text-secondary">Loading simulator results...</div>;

  if (!data.length) return (
    <div className="glass-panel" style={{ padding: '3rem', textAlign: 'center' }}>
      <AlertTriangle size={48} className="text-warning mx-auto mb-4" />
      <h3 className="title" style={{ fontSize: '2rem' }}>No Backtest Found</h3>
      <p className="subtitle">Run the backend backtester script to simulate strategies.</p>
    </div>
  );

  const formatStrategyName = (name) => {
    return name.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
  };

  return (
    <div className="flex-col gap-6" style={{ display: 'flex' }}>
      <div className="grid grid-cols-3 gap-6">
        <div className="glass-panel" style={{ padding: '1.5rem', gridColumn: 'span 2' }}>
          <div className="flex items-center gap-2 mb-6">
            <Zap className="text-primary" />
            <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>Strategy Walk-Forward Performance (Since 2021)</h3>
          </div>
          
          <div style={{ height: '400px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
                <XAxis dataKey="strategy" tickFormatter={formatStrategyName} stroke="var(--text-secondary)" axisLine={false} tickLine={false} />
                <YAxis stroke="var(--text-secondary)" tickFormatter={val => `${val}%`} axisLine={false} tickLine={false} />
                <Tooltip 
                  formatter={(value, name) => [
                    name === 'Total Return (%)' ? `${value.toFixed(1)}%` : value,
                    name
                  ]}
                  contentStyle={{ backgroundColor: 'var(--bg-tertiary)', border: '1px solid var(--border-subtle)', borderRadius: '8px' }}
                />
                <Bar dataKey="total_return" name="Total Return (%)" fill="var(--accent-primary)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="flex-col gap-4" style={{ display: 'flex', gridColumn: 'span 1' }}>
          {data.sort((a,b) => b.total_return - a.total_return).map((strat, i) => (
            <motion.div 
              key={strat.strategy}
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.1 }}
              className="glass-panel" style={{ padding: '1.5rem', borderLeft: i === 0 ? '4px solid var(--accent-secondary)' : i === data.length - 1 ? '4px solid var(--accent-danger)' : '1px solid var(--border-subtle)' }}
            >
              <div className="flex justify-between items-center mb-2">
                <span className="font-bold font-outfit">{formatStrategyName(strat.strategy)}</span>
                <span className={`badge ${strat.total_return > 0 ? 'badge-success' : 'badge-danger'}`}>
                  {strat.total_return > 0 ? '+' : ''}{strat.total_return.toFixed(1)}%
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-sm">
                <div>
                  <span className="text-secondary text-xs block">Win Rate</span>
                  <span className="font-mono">{strat.win_rate.toFixed(1)}%</span>
                </div>
                <div>
                  <span className="text-secondary text-xs block">Avg Trade</span>
                  <span className="font-mono">{strat.avg_return > 0 ? '+' : ''}{strat.avg_return.toFixed(2)}%</span>
                </div>
                <div>
                  <span className="text-secondary text-xs block">Trades</span>
                  <span className="font-mono">{strat.trades} executed</span>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
      </div>
      
      <div className="glass-panel" style={{ padding: '1.5rem' }}>
        <h3 className="font-bold text-lg mb-4 flex items-center gap-2"><Briefcase size={20} /> Capital Simulation (₹1,00,000 Base)</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Strategy Rules</th>
              <th>Final Capital</th>
              <th>Net PnL</th>
              <th>Efficiency (PnL per Trade)</th>
            </tr>
          </thead>
          <tbody>
            {data.sort((a,b) => b.total_pnl - a.total_pnl).map((strat, i) => (
              <tr key={strat.strategy}>
                <td className="font-medium">{formatStrategyName(strat.strategy)}</td>
                <td className="font-mono text-lg">₹{(strat.final_capital).toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                <td className={`font-mono font-bold ${strat.total_pnl > 0 ? 'text-green' : 'text-red'}`}>
                  {strat.total_pnl > 0 ? '+' : ''}₹{strat.total_pnl.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                </td>
                <td className="text-secondary">
                  {strat.trades > 0 ? `₹${(strat.total_pnl / strat.trades).toLocaleString(undefined, { maximumFractionDigits: 0 })}/trade` : '-'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default Backtester;
