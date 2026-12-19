import React from 'react';
import { pinwheel } from 'ldrs';

pinwheel.register();

const LoadingScreen: React.FC = () => (
  <div className="loading-screen">
    <l-pinwheel size="100" stroke="4" speed="0.9" color="white"></l-pinwheel>
  </div>
);

export default LoadingScreen;
