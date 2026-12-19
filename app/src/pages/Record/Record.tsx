import React, { useCallback, useEffect, useRef, useState } from 'react';
import Webcam from 'react-webcam';
import { FaGraduationCap, FaQuestionCircle } from 'react-icons/fa';
import LoadingScreen from '../../components/LoadingScreen';
import Modal from '../../components/Modal';
import { SilhouetteToggle, TutorialOverlay } from '../../components/CameraHints';
import { useLanguage } from '../../contexts/LanguageContext';
import { useFrameStream } from '../../hooks/useFrameStream';
import { useTutorialHint } from '../../hooks/useTutorialHint';
import { useServerMessage, useSocket } from '../../socket';
import { t } from '../../translation';
import './Record.css';

const COUNTDOWN_SECONDS = 3;

const Record: React.FC = () => {
  const { send, isConnected } = useSocket();
  const { language } = useLanguage();
  const webcamRef = useRef<Webcam>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const tutorial = useTutorialHint();
  const [isCameraOn, setIsCameraOn] = useState(false);
  const [countdown, setCountdown] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [chunks, setChunks] = useState<Blob[]>([]);
  const [signName, setSignName] = useState('');
  const [showSilhouette, setShowSilhouette] = useState(true);
  const [isHelpOpen, setIsHelpOpen] = useState(false);
  const [isLearnOpen, setIsLearnOpen] = useState(false);

  // Landmarks are buffered on the server only while the video is recording,
  // so the stored sign and its preview cover the same frames.
  useFrameStream(webcamRef, isRecording, (frame) => send('record', { args: [frame] }));

  const startRecording = useCallback(() => {
    const stream = webcamRef.current?.stream;
    if (!stream) return;
    const recorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) setChunks((prev) => [...prev, event.data]);
    };
    recorder.start();
    recorderRef.current = recorder;
    setIsRecording(true);
  }, []);

  const stopRecording = useCallback(() => {
    if (!recorderRef.current || !isRecording) return;
    recorderRef.current.stop();
    setIsRecording(false);
    setIsSaving(true);
  }, [isRecording]);

  useEffect(() => {
    if (countdown > 0) {
      const timer = setTimeout(() => setCountdown(countdown - 1), 1000);
      return () => clearTimeout(timer);
    }
    if (isCameraOn && !isRecording && !isSaving) startRecording();
  }, [countdown, isCameraOn, isRecording, isSaving, startRecording]);

  // The server answers each frame with whether the user has opened their mouth.
  useServerMessage('record', (mouthOpen) => {
    if (mouthOpen === true) stopRecording();
  });

  const handleClick = () => {
    if (isRecording) {
      stopRecording();
    } else if (!isSaving) {
      send('reset_data');
      setIsCameraOn(true);
      setCountdown(COUNTDOWN_SECONDS);
      tutorial.dismiss();
    }
  };

  const reset = () => {
    setIsCameraOn(false);
    setIsSaving(false);
    setSignName('');
    setChunks([]);
  };

  const save = () => {
    if (!signName || chunks.length === 0) return;
    const reader = new FileReader();
    reader.onloadend = () => {
      const base64 = (reader.result as string).split(',')[1];
      send('stop_recording', { kwargs: { name: signName, video_data: base64 } });
      reset();
    };
    reader.readAsDataURL(new Blob(chunks, { type: 'video/webm' }));
  };

  const stop = (e: React.MouseEvent) => e.stopPropagation();

  return (
    <div onClick={handleClick} className="record-container">
      <button
        className="help-button"
        onClick={(e) => {
          stop(e);
          setIsHelpOpen(true);
        }}
        aria-label={t('help', language)}
      >
        <FaQuestionCircle size={20} />
        {t('Help', language)}
      </button>
      <button
        className="secondary-button"
        onClick={(e) => {
          stop(e);
          setIsLearnOpen(true);
          setTimeout(() => setIsLearnOpen(false), 5000);
        }}
        aria-label={t('educational_resource', language)}
      >
        <FaGraduationCap size={20} />
        {t('Want to Learn?', language)}
      </button>

      {isHelpOpen && (
        <Modal onClose={() => setIsHelpOpen(false)} closeLabel={t('Close Help Modal', language)}>
          <h2>{t('Recording Instructions', language)}</h2>
          <p>{t('This is the Record feature.', language)}</p>
          <h3>{t('Starting the Recording', language)}</h3>
          <p>
            {t(
              'Press anywhere on the screen to start. The blur will disappear, and after a 3-second countdown, you can begin signing. Make sure to adjust your position so your face and hands align with the person outline on the screen.',
              language,
            )}
          </p>
          <h3>{t('Ending the Recording', language)}</h3>
          <p>
            {t('To end the recording, simply open your mouth. This will stop the recording automatically.', language)}
          </p>
          <h3>{t('Saving Your Sign', language)}</h3>
          <p>
            {t(
              'Once the recording ends, enter a name for your sign and press "Save" to store it. You can view or delete past recordings in the "Files" section.',
              language,
            )}
          </p>
          <h3>{t('Recording Tips', language)}</h3>
          <p>
            {t('keep_hands_in_frame', language)}
            <br />
            {t('one_hand_sign_tip', language)}
          </p>
        </Modal>
      )}

      {isLearnOpen && (
        <Modal onClose={() => setIsLearnOpen(false)} closeLabel={t('Close Education Popup', language)}>
          <p>
            {t('new learning', language)}{' '}
            <a href="https://www.handspeak.com/word/most-used/" target="_blank" rel="noopener noreferrer">
              Handspeak.com
            </a>
          </p>
        </Modal>
      )}

      {!isConnected && <LoadingScreen />}

      <Webcam audio={false} ref={webcamRef} className={`record-video-element ${isCameraOn ? 'visible' : 'blurred'}`} />

      {!isCameraOn && tutorial.visible && <TutorialOverlay fading={tutorial.fading} hintKey="tap_to_start_recording" />}

      {isCameraOn && showSilhouette && <img src="/greyperson.png" className="record-overlay-image" alt="" />}

      {countdown > 0 && <div className="countdown-overlay">{countdown}</div>}

      {isSaving && (
        <div className="save-overlay" onClick={stop}>
          <input
            type="text"
            placeholder={t('enter_sign_name', language)}
            value={signName}
            onChange={(e) => setSignName(e.target.value)}
            aria-label={t('enter_sign_name', language)}
          />
          <div>
            <button onClick={save} aria-label={t('save_recording', language)}>
              {t('save', language)}
            </button>
            <button onClick={reset} aria-label={t('cancel_saving', language)}>
              {t('cancel', language)}
            </button>
          </div>
        </div>
      )}

      {isRecording && <div className="record-hint">{t('open_mouth_to_stop', language)}</div>}

      <SilhouetteToggle visible={showSilhouette} onToggle={() => setShowSilhouette((v) => !v)} />
    </div>
  );
};

export default Record;
