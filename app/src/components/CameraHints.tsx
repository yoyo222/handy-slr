import React from 'react';
import { FaArrowUp } from 'react-icons/fa';
import { useLanguage } from '../contexts/LanguageContext';
import { t } from '../translation';

/** Overlay shown on a paused camera view, telling the user how to start. */
export const TutorialOverlay: React.FC<{ fading: boolean; hintKey: string }> = ({ fading, hintKey }) => {
  const { language } = useLanguage();
  return (
    <div className={`tutorial-overlay ${fading ? 'fade-out' : ''}`}>
      <div className="tutorial-content">
        <div className="tutorial-message">
          <span className="pulse-dot"></span>
          {t('screen_paused', language)}
        </div>
        <div className="tutorial-instructions">
          <FaArrowUp size={13} aria-hidden="true" /> {t('press_help_for_instructions', language)}
        </div>
        <div className="tutorial-hint">{t(hintKey, language)}</div>
      </div>
    </div>
  );
};

/** Button that shows or hides the body-position silhouette over the camera. */
export const SilhouetteToggle: React.FC<{ visible: boolean; onToggle: () => void }> = ({ visible, onToggle }) => {
  const { language } = useLanguage();
  return (
    <button
      className="toggle-overlay-button"
      onClick={(e) => {
        e.stopPropagation();
        onToggle();
      }}
      aria-checked={visible}
      role="switch"
      aria-label={visible ? t('hide_overlay', language) : t('show_overlay', language)}
    />
  );
};
