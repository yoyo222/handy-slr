import React, { useCallback, useState } from 'react';
import LoadingScreen from './components/LoadingScreen';
import Sidebar from './components/Sidebar';
import { LanguageProvider } from './contexts/LanguageContext';
import { ThemeProvider } from './contexts/ThemeContext';
import { useSignLibrary } from './hooks/useSignLibrary';
import Auth from './pages/Auth/Auth';
import Record from './pages/Record/Record';
import Saved from './pages/Saved/Saved';
import Settings from './pages/Settings/Settings';
import Translate from './pages/Translate/Translate';
import { SocketProvider, useSocket } from './socket';
import './App.css';
import './styles/video.css';

type View = 'dashboard' | 'record' | 'saved' | 'settings';

const Shell: React.FC = () => {
  const { send, isConnected } = useSocket();
  const library = useSignLibrary();
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [view, setView] = useState<View>('dashboard');
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const { request } = library;
  const onAuthenticated = useCallback(() => {
    setIsAuthenticated(true);
    setView('dashboard');
    request();
  }, [request]);

  const logout = () => {
    setIsAuthenticated(false);
    library.setFolders([]);
    send('logout');
  };

  const page = () => {
    switch (view) {
      case 'record':
        return <Record />;
      case 'saved':
        return <Saved folders={library.folders} setFolders={library.setFolders} onRefresh={library.request} />;
      case 'settings':
        return <Settings />;
      default:
        return <Translate />;
    }
  };

  return (
    <div className="app-container">
      {isAuthenticated && (
        <Sidebar
          isOpen={isSidebarOpen}
          toggleSidebar={() => setIsSidebarOpen((open) => !open)}
          setCurrentComponent={(name) => setView(name as View)}
          onLogout={logout}
        />
      )}
      <div className={`home-section ${isSidebarOpen ? 'sidebar-open' : 'sidebar-closed'}`}>
        {isAuthenticated && (!isConnected || !library.isReady) && <LoadingScreen />}
        {isAuthenticated ? page() : <Auth onAuthenticated={onAuthenticated} />}
      </div>
    </div>
  );
};

const App: React.FC = () => (
  <ThemeProvider>
    <LanguageProvider>
      <SocketProvider>
        <Shell />
      </SocketProvider>
    </LanguageProvider>
  </ThemeProvider>
);

export default App;
