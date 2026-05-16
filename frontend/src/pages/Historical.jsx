import React, { useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import { motion } from 'framer-motion';
import { Database, Search } from 'lucide-react';

const Historical = () => {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [totalCount, setTotalCount] = useState(0);
  const [searchTerm, setSearchTerm] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');

  // Debounce search input (300ms)
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchTerm);
      setPage(1); // Reset to page 1 on new search
    }, 300);
    return () => clearTimeout(timer);
  }, [searchTerm]);

  // Fetch data from server with search query
  const fetchData = useCallback(async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ page, per_page: 15 });
      if (debouncedSearch) params.append('search', debouncedSearch);
      const res = await axios.get(`/api/historical?${params.toString()}`);
      setData(res.data.data);
      setTotalPages(res.data.total_pages);
      setTotalCount(res.data.total);
    } catch (err) {
      console.error(err);
    }
    setLoading(false);
  }, [page, debouncedSearch]);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  return (
    <div className="flex-col gap-6" style={{ display: 'flex' }}>
      <div className="glass-panel" style={{ padding: '1.5rem' }}>
        <div className="flex justify-between items-center mb-6">
          <div className="flex items-center gap-2">
            <Database className="text-primary" />
            <h3 className="font-bold text-lg" style={{ fontFamily: 'Outfit' }}>IPO Database Explorer</h3>
            <span className="badge badge-info" style={{ marginLeft: '0.5rem' }}>{totalCount} IPOs</span>
          </div>
          
          <div className="flex gap-4">
            <div className="flex items-center gap-2" style={{ background: 'rgba(0,0,0,0.3)', padding: '0.5rem 1rem', borderRadius: 'var(--radius-full)', border: '1px solid var(--border-subtle)', minWidth: '280px' }}>
              <Search size={16} className="text-secondary" />
              <input 
                type="text" 
                placeholder="Search across all IPOs and sectors..." 
                style={{ background: 'transparent', border: 'none', color: '#fff', outline: 'none', width: '100%' }}
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
              {searchTerm && (
                <button 
                  onClick={() => setSearchTerm('')}
                  style={{ background: 'none', border: 'none', color: 'var(--text-secondary)', cursor: 'pointer', fontSize: '1rem' }}
                >✕</button>
              )}
            </div>
          </div>
        </div>

        {loading ? (
          <div className="text-center p-8 text-secondary">Loading data...</div>
        ) : data.length === 0 ? (
          <div className="text-center p-8 text-secondary">
            No IPOs found {debouncedSearch ? `matching "${debouncedSearch}"` : ''}
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Company Name</th>
                  <th>Listing Date</th>
                  <th>Sector</th>
                  <th>Issue Size (Cr)</th>
                  <th>Issue Price</th>
                  <th>Sub (x)</th>
                  <th>Listing Gain</th>
                </tr>
              </thead>
              <tbody>
                {data.map((ipo, i) => (
                  <motion.tr 
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.03 }}
                    key={`${ipo.company_name}-${i}`}
                  >
                    <td className="font-medium text-primary">{ipo.company_name}</td>
                    <td className="text-secondary text-sm">{ipo.listing_date ? new Date(ipo.listing_date).toLocaleDateString() : '—'}</td>
                    <td>
                      <span className="badge" style={{ background: 'rgba(255,255,255,0.05)', color: 'var(--text-secondary)' }}>
                        {ipo.sector || 'Unknown'}
                      </span>
                    </td>
                    <td className="text-secondary font-mono">₹{ipo.issue_size_cr != null ? Math.round(ipo.issue_size_cr) : '—'}</td>
                    <td className="font-mono">₹{ipo.issue_price}</td>
                    <td className="font-mono">{ipo.total_subscription_x != null ? ipo.total_subscription_x.toFixed(1) : '—'}x</td>
                    <td>
                      <span className={`font-bold ${ipo.listing_gain_pct > 0 ? 'text-green' : 'text-red'}`}>
                        {ipo.listing_gain_pct > 0 ? '+' : ''}{ipo.listing_gain_pct != null ? ipo.listing_gain_pct.toFixed(1) : '—'}%
                      </span>
                    </td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
            
            {/* Pagination */}
            <div className="flex justify-between items-center mt-6">
              <span className="text-sm text-secondary">
                Page {page} of {totalPages} · {totalCount} total results
              </span>
              <div className="flex gap-2">
                <button 
                  className="btn btn-secondary" 
                  disabled={page === 1}
                  onClick={() => setPage(p => Math.max(1, p - 1))}
                  style={{ padding: '0.5rem 1rem', fontSize: '0.875rem' }}
                >
                  Previous
                </button>
                <button 
                  className="btn btn-primary" 
                  disabled={page >= totalPages}
                  onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  style={{ padding: '0.5rem 1rem', fontSize: '0.875rem' }}
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default Historical;
