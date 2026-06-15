import React from 'react';
import { NavLink } from 'react-router-dom';
import { MessageSquare, Database, Search, LayoutDashboard, Settings } from 'lucide-react';
import { clsx } from 'clsx';

export default function Sidebar() {
  const links = [
    { name: 'Dashboard', path: '/', icon: LayoutDashboard },
    { name: 'Chat', path: '/chat', icon: MessageSquare },
    { name: 'Memory Store', path: '/store', icon: Database },
    { name: 'Memory Search', path: '/search', icon: Search },
  ];

  return (
    <aside className="w-64 bg-surface border-r border-border h-screen flex flex-col">
      <div className="p-6 border-b border-border flex items-center gap-3">
        <div className="w-8 h-8 rounded bg-primary flex items-center justify-center">
          <Database className="text-white w-5 h-5" />
        </div>
        <h1 className="text-xl font-semibold text-text tracking-tight">LocalMemory<span className="text-primary">AI</span></h1>
      </div>
      
      <div className="flex-1 overflow-y-auto py-6 px-4 flex flex-col gap-2">
        {links.map((link) => {
          const Icon = link.icon;
          return (
            <NavLink
              key={link.path}
              to={link.path}
              className={({ isActive }) => clsx(
                "flex items-center gap-3 px-3 py-2.5 rounded-md transition-colors font-medium text-sm",
                isActive 
                  ? "bg-primary/10 text-primary" 
                  : "text-textMuted hover:bg-surfaceHover hover:text-text"
              )}
            >
              <Icon className="w-5 h-5" />
              {link.name}
            </NavLink>
          );
        })}
      </div>

      <div className="p-4 border-t border-border">
        <div className="flex items-center gap-3 px-3 py-2 text-sm font-medium text-textMuted cursor-pointer hover:bg-surfaceHover rounded-md transition-colors">
          <Settings className="w-5 h-5" />
          Settings
        </div>
      </div>
    </aside>
  );
}
