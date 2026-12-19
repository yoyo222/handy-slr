import React, { useState } from 'react';
import { ChevronLeft, Folder, RefreshCw, Search, Trash2 } from 'lucide-react';
import Modal from '../../components/Modal';
import { useLanguage } from '../../contexts/LanguageContext';
import { SignFolder, VideoFile, useSocket } from '../../socket';
import { t } from '../../translation';
import './Saved.css';

interface SavedProps {
  folders: SignFolder[];
  setFolders: React.Dispatch<React.SetStateAction<SignFolder[]>>;
  onRefresh: () => void;
}

/** Browse, describe and delete registered signs and their recordings. */
const Saved: React.FC<SavedProps> = ({ folders, setFolders, onRefresh }) => {
  const { send } = useSocket();
  const { language } = useLanguage();
  const [query, setQuery] = useState('');
  const [openName, setOpenName] = useState<string | null>(null);
  const [selectedFolders, setSelectedFolders] = useState<string[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [playing, setPlaying] = useState<VideoFile | null>(null);

  const open = folders.find((f) => f.name === openName) ?? null;
  const visible = folders.filter((f) => f.name.toLowerCase().includes(query.toLowerCase()));
  const toggle = (list: string[], name: string) =>
    list.includes(name) ? list.filter((n) => n !== name) : [...list, name];

  const openFolder = (name: string) => {
    setOpenName(name);
    setSelectedFiles([]);
  };

  const close = () => {
    setOpenName(null);
    setSelectedFiles([]);
    setQuery('');
  };

  const deleteSelected = () => {
    if (open && selectedFiles.length > 0) {
      setFolders((prev) =>
        prev.map((f) =>
          f.name === open.name ? { ...f, files: f.files.filter((v) => !selectedFiles.includes(v.name)) } : f,
        ),
      );
      send('delete_files', { kwargs: { folder: open.name, files: selectedFiles } });
      setSelectedFiles([]);
    } else if (!open && selectedFolders.length > 0) {
      setFolders((prev) => prev.filter((f) => !selectedFolders.includes(f.name)));
      send('delete_folders', { kwargs: { folders: selectedFolders } });
      setSelectedFolders([]);
    }
  };

  const updateDescription = (description: string) => {
    if (!open) return;
    setFolders((prev) => prev.map((f) => (f.name === open.name ? { ...f, description } : f)));
    send('update_description', { kwargs: { folder: open.name, description } });
  };

  const selectionCount = open ? selectedFiles.length : selectedFolders.length;

  return (
    <div className="file-viewer">
      <div className="container">
        <div className="viewer-card">
          <div className="viewer-header">
            {open && (
              <button onClick={close} className="back-button" aria-label={t('back', language)}>
                <ChevronLeft />
              </button>
            )}
            <h1>{open ? open.name : t('saved_files', language)}</h1>
            {selectionCount > 0 && (
              <button onClick={deleteSelected} className="delete-button">
                <Trash2 />
                {t('delete_selected', language)} ({selectionCount})
              </button>
            )}
            <button onClick={onRefresh} className="refresh-button" aria-label={t('refresh', language)}>
              <RefreshCw />
            </button>
          </div>

          {!open && (
            <div className="search-container">
              <Search className="search-icon" />
              <input
                type="text"
                placeholder={t('search_folders', language)}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="search-input"
              />
            </div>
          )}

          <div className="viewer-content">
            {!open ? (
              <div className="scrollable-container">
                <div className="grid-container">
                  {visible.map((folder) => (
                    <button key={folder.name} onClick={() => openFolder(folder.name)} className="folder-item">
                      <div
                        className={`folder-icon-container ${selectedFolders.includes(folder.name) ? 'selected' : ''}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedFolders((prev) => toggle(prev, folder.name));
                        }}
                      >
                        <Folder className="folder-icon" />
                      </div>
                      <span className="folder-name">{folder.name}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="folder-content">
                <div className="description-container">
                  <textarea
                    value={open.description}
                    onChange={(e) => updateDescription(e.target.value)}
                    className="description-input"
                    placeholder={t('add_description', language)}
                  />
                </div>
                <div className="scrollable-container">
                  <div className="files-grid">
                    {open.files.map((file) => (
                      <div key={file.name} className="file-item">
                        <input
                          type="checkbox"
                          checked={selectedFiles.includes(file.name)}
                          onChange={() => setSelectedFiles((prev) => toggle(prev, file.name))}
                          className="file-checkbox"
                        />
                        <button onClick={() => setPlaying(file)} className="file-button">
                          <span>{file.name}</span>
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {playing && (
        <Modal onClose={() => setPlaying(null)} closeLabel={t('close', language)}>
          <video controls className="video-player" src={`data:video/webm;base64,${playing.video}`}>
            {t('browser_not_support', language)}
          </video>
        </Modal>
      )}
    </div>
  );
};

export default Saved;
