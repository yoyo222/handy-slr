import React, { useRef, useState } from 'react';
import Webcam from 'react-webcam';
import { FaCopy, FaQuestionCircle } from 'react-icons/fa';
import Modal from '../../components/Modal';
import { SilhouetteToggle, TutorialOverlay } from '../../components/CameraHints';
import { useLanguage } from '../../contexts/LanguageContext';
import { useFrameStream } from '../../hooks/useFrameStream';
import { useTutorialHint } from '../../hooks/useTutorialHint';
import { TranslateResult, useServerMessage, useSocket } from '../../socket';
import { t } from '../../translation';

const MAX_SUBTITLE_WORDS = 15;

const Translate: React.FC = () => {
  const { send } = useSocket();
  const { language } = useLanguage();
  const webcamRef = useRef<Webcam>(null);
  const tutorial = useTutorialHint();
  const [isLive, setIsLive] = useState(false);
  const [showSilhouette, setShowSilhouette] = useState(true);
  const [isHelpOpen, setIsHelpOpen] = useState(false);
  const [isCopied, setIsCopied] = useState(false);
  const [subtitle, setSubtitle] = useState('');
  const [hands, setHands] = useState<[boolean, boolean]>([false, false]);

  useFrameStream(webcamRef, isLive, (frame) => send('receive', { args: [frame] }));

  useServerMessage('receive', (result) => {
    const { hands, sentence } = result as TranslateResult;
    setHands(hands);
    if (sentence !== undefined) setSubtitle(sentence);
  });

  const toggleLive = () => {
    setIsLive((live) => !live);
    send('reset_data');
    setSubtitle('');
  };

  const copySubtitle = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!subtitle) return;
    navigator.clipboard
      .writeText(subtitle)
      .then(() => {
        setIsCopied(true);
        setTimeout(() => setIsCopied(false), 2000);
      })
      .catch((err) => console.error('Copy failed:', err));
  };

  const handDetected = hands[0] || hands[1];

  return (
    <div onClick={toggleLive} className="video-container home-container">
      <button
        className="help-button"
        onClick={(e) => {
          e.stopPropagation();
          setIsHelpOpen(true);
        }}
        aria-label={t('help', language)}
      >
        <FaQuestionCircle size={20} />
        {t('Help', language)}
      </button>

      <button className="secondary-button" onClick={copySubtitle} aria-label={t('copy_subtitles', language)}>
        <FaCopy size={20} />
        {t('Copy as text', language)}
      </button>

      {isHelpOpen && (
        <Modal onClose={() => setIsHelpOpen(false)} closeLabel={t('Close Help Modal', language)}>
          <h2>{t('How to Use', language)}</h2>
          <p>{t('Help Instructions', language)}:</p>
          <p>
            {t(
              'This app translates sign language into subtitles below your screen. Here’s how to get started:',
              language,
            )}
          </p>
          <h3>{t('Start Signing', language)}</h3>
          <p>
            {t(
              'Tap anywhere on the screen to begin. When the blur disappears, align your face with the outline for accurate sign recognition.',
              language,
            )}
          </p>
          <h3>{t('Positioning for Signs', language)}</h3>
          <p>
            {t('- For two-handed signs, stay within the frame.', language)}
            <br />
            {t(
              '- For one-handed signs (like the alphabet), rest your left hand on your stomach, as shown in the outline.',
              language,
            )}
          </p>
          <h3>{t('Device Limitations', language)}</h3>
          <p>
            {t(
              'Tracking may be slower on some devices. If subtitles aren’t appearing, try signing a bit slower.',
              language,
            )}
          </p>
          <h3>{t('Copying Subtitles', language)}</h3>
          <p>{t('Press the "Copy" button under this help section to copy subtitles.', language)}</p>
          <h3>{t('Disabling the Outline', language)}</h3>
          <p>{t('To hide the outline, tap the button in the bottom-right corner of the screen.', language)}</p>
        </Modal>
      )}

      {isCopied && (
        <Modal onClose={() => setIsCopied(false)} closeLabel={t('close_copy_popup', language)}>
          <p>{t('Copied to your clipboard!', language)}</p>
        </Modal>
      )}

      <Webcam
        audio={false}
        ref={webcamRef}
        className={`video-element ${isLive ? 'visible' : 'blurred'}`}
        style={{ objectFit: 'cover' }}
      />

      {isLive && showSilhouette && <img src="/greyperson.png" className="overlay-image" alt="" />}

      {!isLive && tutorial.visible && <TutorialOverlay fading={tutorial.fading} hintKey="tap_to_start_translating" />}

      {subtitle && (
        <div className="subtitle-container">
          <p className="subtitle-text">{subtitle.split(' ').slice(-MAX_SUBTITLE_WORDS).join(' ')}</p>
        </div>
      )}

      {isLive && (
        <div className={`hand-indicator ${handDetected ? 'detected' : 'missing'}`}>
          <span className="indicator-label">{t(handDetected ? 'hands_detected' : 'hands_missing', language)}</span>
        </div>
      )}

      <SilhouetteToggle visible={showSilhouette} onToggle={() => setShowSilhouette((v) => !v)} />
    </div>
  );
};

export default Translate;
