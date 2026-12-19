import React from 'react';

interface ModalProps {
  onClose: () => void;
  closeLabel: string;
  children: React.ReactNode;
}

const Modal: React.FC<ModalProps> = ({ onClose, closeLabel, children }) => (
  <div className="modal-overlay" onClick={onClose}>
    <div className="modal-content" onClick={(e) => e.stopPropagation()}>
      <button className="modal-close-button" onClick={onClose} aria-label={closeLabel}>
        &times;
      </button>
      {children}
    </div>
  </div>
);

export default Modal;
