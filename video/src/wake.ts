import {makeProject} from '@motion-canvas/core';

import wakeWave from './scenes/wake_wave?scene';
import wakeSpectrum from './scenes/wake_spectrum?scene';
import wakePicture from './scenes/wake_picture?scene';
import wakeCode from './scenes/wake_code?scene';

export default makeProject({
  scenes: [wakeWave, wakeSpectrum, wakePicture, wakeCode],
});
