import React, { useEffect, useState } from 'react';
import { getMemoryStats, getHealth } from '../api/client';
import { Database, Server, Clock, Search } from 'lucide-react';

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [healthData, statsData] = await Promise.all([
          getHealth(),
          getMemoryStats()
        ]);
        setHealth(healthData);
        setStats(statsData);
      } catch (error) {
        console.error("Error fetching dashboard data", error);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary"></div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-8">
      <header className="mb-8">
        <h2 className="text-3xl font-bold text-text tracking-tight mb-2">System Dashboard</h2>
        <p className="text-textMuted">Overview of your LocalMemoryAI backend and vector storage.</p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        <StatCard 
          icon={Server} 
          title="System Status" 
          value={health?.status === 'ok' ? 'Online' : 'Offline'} 
          status={health?.status === 'ok' ? 'success' : 'error'}
        />
        <StatCard 
          icon={Database} 
          title="Total Memories" 
          value={stats?.total_documents || 0} 
        />
        <StatCard 
          icon={Clock} 
          title="Short-Term Turns" 
          value={stats?.short_term_turns || 0} 
        />
        <StatCard 
          icon={Search} 
          title="Embedding Model" 
          value={stats?.embedding_model || 'Unknown'}
          valueSize="text-lg"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div className="card">
          <h3 className="text-xl font-semibold mb-6 flex items-center gap-2">
            <Database className="w-5 h-5 text-primary" />
            Memory Composition
          </h3>
          {stats?.by_memory_type && Object.keys(stats.by_memory_type).length > 0 ? (
            <div className="space-y-4">
              {Object.entries(stats.by_memory_type).map(([type, count]) => (
                <div key={type} className="flex items-center justify-between">
                  <span className="text-textMuted capitalize">{type.replace('_', ' ')}</span>
                  <div className="flex items-center gap-3 w-1/2">
                    <div className="flex-1 h-2 bg-surfaceHover rounded-full overflow-hidden">
                      <div 
                        className="h-full bg-primary rounded-full" 
                        style={{ width: `${(count / stats.total_documents) * 100}%` }}
                      />
                    </div>
                    <span className="font-medium text-sm">{count}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-center py-8 text-textMuted">
              No memories stored yet.
            </div>
          )}
        </div>

        <div className="card">
          <h3 className="text-xl font-semibold mb-6">Backend Info</h3>
          <div className="space-y-4">
            <InfoRow label="Application" value={health?.app} />
            <InfoRow label="Version" value={health?.version} />
            <InfoRow label="Collection Name" value={stats?.collection_name} />
          </div>
        </div>
      </div>
    </div>
  );
}

function StatCard({ icon: Icon, title, value, status = 'default', valueSize = "text-3xl" }) {
  return (
    <div className="card hover:border-primary/50 transition-colors duration-300">
      <div className="flex items-start justify-between mb-4">
        <div className="p-2 bg-surfaceHover rounded-lg">
          <Icon className="w-5 h-5 text-textMuted" />
        </div>
        {status === 'success' && (
          <span className="flex items-center gap-1.5 text-xs font-medium text-green-400 bg-green-400/10 px-2 py-1 rounded-full">
            <span className="w-1.5 h-1.5 rounded-full bg-green-400"></span> Active
          </span>
        )}
        {status === 'error' && (
          <span className="flex items-center gap-1.5 text-xs font-medium text-red-400 bg-red-400/10 px-2 py-1 rounded-full">
            <span className="w-1.5 h-1.5 rounded-full bg-red-400"></span> Error
          </span>
        )}
      </div>
      <div>
        <p className="text-textMuted text-sm font-medium mb-1">{title}</p>
        <p className={`font-bold text-text tracking-tight ${valueSize}`}>{value}</p>
      </div>
    </div>
  );
}

function InfoRow({ label, value }) {
  return (
    <div className="flex items-center justify-between py-2 border-b border-border last:border-0">
      <span className="text-textMuted">{label}</span>
      <span className="font-medium text-text">{value || 'N/A'}</span>
    </div>
  );
}
