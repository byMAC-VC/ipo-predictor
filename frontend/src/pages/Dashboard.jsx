import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar, Legend } from 'recharts';
import { ArrowUpRight, ArrowDownRight, TrendingUp, Users, Activity, BarChart3 } from 'lucide-react';
import { motion } from 'framer-motion';

const StatCard = ({ title, value, subtext, icon, trend, delay }) => (
  <motion.div 
    initial={{ opacity: 0, scale: 0.95 }}
    animate={{ opacity: 1, scale: 1 }}
    transition={{ duration: 0.4, delay }}
    className="glass-panel" 
    style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}
  >
    <div className="flex justify-between items-center w-full">
      <div style={{ color: 'var(--text-secondary)' }}>
        {icon}
      </div>
      {trend && (
        <div className={`badge ${trend > 0 ? 'badge-success' : 'badge-danger'} flex items-center gap-2`}>
          {trend > 0 ? <ArrowUpRight size={14} /> : <ArrowDownRight size={14} />}
          {Math.abs(trend)}%
        </div>
      )}
    </div>
    <div>
      <h3 style={{ fontSize: '2rem', fontWeight: 700, margin: '0 0 0.25rem 0', color: '#fff', fontFamily: 'Outfit' }}>
        {value}
      </h3>
      <p className="text-secondary text-sm">{title}</p>
    </div>
    {subtext && <div className="text-xs text-tertiary">{subtext}</div>}
  </motion.div>
);

const Dashboard = () => {
  const [stats, setStats] = useState(null);
  const [trendData, setTrendData] = useState([]);
  const [sectorData, setSectorData] = useState([]);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const statsRes = await axios.get('/api/stats');
        setStats(statsRes.data);
        
        const trendRes = await axios.get('/api/charts/distribution?type=yearly_trend');
        if (trendRes.data && trendRes.data.years) {
          const formattedTrend = trendRes.data.years.map((y, i) => ({
            year: y.toString(),
            return: trendRes.data.avg_returns[i],
            count: trendRes.data.ipo_counts[i]
          }));
          setTrendData(formattedTrend);
        }

        const sectorRes = await axios.get('/api/charts/distribution?type=sector_performance');
        if (sectorRes.data && sectorRes.data.categories) {
          const formattedSector = sectorRes.data.categories.map((c, i) => ({
            name: c,
            return: sectorRes.data.values[i],
            count: sectorRes.data.counts[i]
          })).slice(0, 7); // top 7
          setSectorData(formattedSector);
        }
      } catch (error) {
        console.error("Error fetching dashboard data", error);
      }
    };
    fetchData();
  }, []);

  if (!stats) return <div className="flex justify-center mt-8"><div className="animate-fade-in text-secondary">Loading statistics...</div></div>;

  return (
    <div className="flex-col gap-6" style={{ display: 'flex' }}>
      <div className="grid grid-cols-4 gap-6">
        <StatCard 
          title="Total IPOs Tracked" 
          value={stats.total_ipos} 
          icon={<Activity size={24} />} 
          subtext={`From ${new Date(stats.date_range.start).getFullYear()} to ${new Date(stats.date_range.end).getFullYear()}`}
          delay={0}
        />
        <StatCard 
          title="Avg Listing Gain" 
          value={`${stats.avg_listing_return}%`} 
          icon={<TrendingUp size={24} />} 
          trend={stats.avg_listing_return}
          subtext="Historical average return on listing day"
          delay={0.1}
        />
        <StatCard 
          title="Positive Listings" 
          value={`${stats.positive_listing_rate}%`} 
          icon={<BarChart3 size={24} />} 
          subtext="Percentage of IPOs that listed at a premium"
          delay={0.2}
        />
        <StatCard 
          title="Avg Oversubscription" 
          value={`${stats.avg_subscription}x`} 
          icon={<Users size={24} />} 
          subtext="Average total subscription multiple"
          delay={0.3}
        />
      </div>

      <div className="grid grid-cols-2 gap-6 mt-4">
        {/* Trend Chart */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.4 }}
          className="glass-panel" style={{ padding: '1.5rem', height: '400px' }}
        >
          <div className="flex justify-between items-center mb-6">
            <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>Yearly Return Trends</h3>
            <span className="badge badge-info">Performance</span>
          </div>
          <ResponsiveContainer width="100%" height="80%">
            <AreaChart data={trendData}>
              <defs>
                <linearGradient id="colorReturn" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="var(--accent-primary)" stopOpacity={0.8}/>
                  <stop offset="95%" stopColor="var(--accent-primary)" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
              <XAxis dataKey="year" stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} axisLine={false} tickLine={false} />
              <YAxis yAxisId="left" stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} axisLine={false} tickLine={false} tickFormatter={(val) => `${val}%`} />
              <Tooltip 
                contentStyle={{ backgroundColor: 'var(--bg-tertiary)', border: '1px solid var(--border-subtle)', borderRadius: '8px' }}
                itemStyle={{ color: '#fff' }}
              />
              <Area yAxisId="left" type="monotone" dataKey="return" name="Avg Return (%)" stroke="var(--accent-primary)" strokeWidth={3} fillOpacity={1} fill="url(#colorReturn)" />
            </AreaChart>
          </ResponsiveContainer>
        </motion.div>

        {/* Sector Performance Chart */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.5 }}
          className="glass-panel" style={{ padding: '1.5rem', height: '400px' }}
        >
          <div className="flex justify-between items-center mb-6">
            <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>Returns by Sector</h3>
            <span className="badge badge-success">Analysis</span>
          </div>
          <ResponsiveContainer width="100%" height="80%">
            <BarChart data={sectorData} layout="vertical" margin={{ left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={true} vertical={false} />
              <XAxis type="number" stroke="var(--text-secondary)" tickFormatter={(val) => `${val}%`}  axisLine={false} tickLine={false} />
              <YAxis dataKey="name" type="category" stroke="var(--text-secondary)" axisLine={false} tickLine={false} width={100} />
              <Tooltip 
                cursor={{ fill: 'rgba(255,255,255,0.05)' }}
                contentStyle={{ backgroundColor: 'var(--bg-tertiary)', border: '1px solid var(--border-subtle)', borderRadius: '8px' }}
              />
              <Bar dataKey="return" name="Avg Return (%)" fill="var(--accent-secondary)" radius={[0, 4, 4, 0]} barSize={20} />
            </BarChart>
          </ResponsiveContainer>
        </motion.div>
      </div>
      
      {/* Model Performance Overview */}
      {stats.model_performance && (
        <motion.div 
          initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.6 }}
          className="glass-panel mt-4" style={{ padding: '1.5rem' }}
        >
          <div className="flex justify-between items-center mb-6">
            <div>
              <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>Model Architecture Performance</h3>
              <p className="text-secondary text-sm mt-1">Classification accuracy and metrics for basic vs full models on out-of-time test sets.</p>
            </div>
            <div className="flex gap-2">
              <span className="badge badge-info">XGBoost Dual-Pipeline</span>
            </div>
          </div>
          
          <div className="grid grid-cols-2 gap-8">
            {Object.entries(stats.model_performance).map(([modelName, data], i) => (
              <div key={modelName} style={{ background: 'rgba(0,0,0,0.2)', padding: '1.5rem', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
                <div className="flex justify-between items-center mb-4">
                  <h4 className="font-bold text-md capitalize" style={{ color: modelName === 'full' ? 'var(--accent-success)' : 'var(--accent-primary)' }}>
                    {modelName} Model ({modelName === 'full' ? 'Post-2018 w/ GMP' : 'Post-2010'})
                  </h4>
                  <span className="text-2xl font-bold font-mono">{(data.classification.accuracy * 100).toFixed(1)}%</span>
                </div>
                
                <div className="flex flex-col gap-3">
                  <div className="flex justify-between items-center">
                    <span className="text-secondary text-sm">Classification Accuracy</span>
                    <div className="w-1/2 bg-gray-800 rounded-full h-2">
                      <div className="bg-blue-500 h-2 rounded-full" style={{ width: `${data.classification.accuracy * 100}%` }}></div>
                    </div>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-secondary text-sm">Regression MAE</span>
                    <span className="font-mono">{data.regression.mae.toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-secondary text-sm">Test Set Size</span>
                    <span className="font-mono">{data.classification.test_size} IPOs</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </motion.div>
      )}
    </div>
  );
};

export default Dashboard;
