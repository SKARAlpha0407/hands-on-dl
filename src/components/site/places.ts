/**
 * Where each lesson sits on the roadmap. The lines come from the prerequisites in the syllabus; only the
 * positions are placed by hand, so that no two lines cross. A new lesson needs a line here.
 */
export const SHEET = { width: 1240, height: 940 };
export const ROW = 76;
export const LANE = 26;

export interface Place {
  /** On the wide map, in units of SHEET. */
  x: number; y: number;
  /** Where the title goes. */
  label: 'below' | 'above' | 'left' | 'right';
  /** On the narrow map: the lane, counted from the left. The row is the number of the lesson. */
  lane: number;
}
const at = (x: number, y: number, label: Place['label'] = 'below', lane = 1): Place => ({ x, y, label, lane });

export const PLACES: Record<string, Place> = {
  '00-start-here': at(120, 92),
  '01-tensors': at(362, 76),
  '02-maths-you-need': at(612, 100),
  '03-linear-regression': at(866, 80),
  '04-gradient-descent': at(1084, 96),
  '05-neurons-and-classification': at(1096, 266),
  '06-hidden-layers': at(860, 250),
  '07-backpropagation': at(612, 272),
  '08-the-training-loop': at(374, 252),
  '09-fit-and-callbacks': at(150, 270),
  '10-honest-evaluation': at(140, 440),
  '11-overfitting-and-regularisation': at(356, 424),
  '12-optimisers-and-schedules': at(580, 442),
  '13-keeping-deep-networks-trainable': at(806, 424, 'above'),
  '14-debugging-and-tuning': at(984, 440, 'right'),
  '15-convolution-and-transfer': at(1132, 590, 'below', 0),
  '16-embeddings-and-recurrence': at(398, 632, 'right', 2),
  '17-attention-and-transformers': at(236, 742, 'left', 2),
  '18-tiny-gpt': at(440, 860, 'below', 2),
  '19-autoencoders-and-vaes': at(640, 632, 'right', 3),
  '20-gans-and-diffusion': at(806, 742, 'below', 3),
  '21-ship-it-responsibly': at(1012, 766),
};

/** Lines that bend more than the usual curve: an SVG path from the first lesson to the second. */
export const ROUTES: Record<string, string> = {
  '04-gradient-descent>05-neurons-and-classification': 'M1084 96C1248 92 1248 270 1096 266',
  '09-fit-and-callbacks>10-honest-evaluation': 'M150 270C-14 274 -14 444 140 440',
  '13-keeping-deep-networks-trainable>16-embeddings-and-recurrence': 'M806 424C780 610 420 500 398 632',
  '13-keeping-deep-networks-trainable>19-autoencoders-and-vaes': 'M806 424C800 560 644 540 640 632',
  '14-debugging-and-tuning>21-ship-it-responsibly': 'M984 440C984 560 1012 650 1012 766',
  '14-debugging-and-tuning>18-tiny-gpt': 'M984 440C930 600 990 800 830 856S560 872 440 860',
  '14-debugging-and-tuning>20-gans-and-diffusion': 'M984 440C980 560 850 630 806 742',
  '16-embeddings-and-recurrence>17-attention-and-transformers': 'M398 632C372 716 262 666 236 742',
  '17-attention-and-transformers>18-tiny-gpt': 'M236 742C240 824 330 862 440 860',
  '19-autoencoders-and-vaes>20-gans-and-diffusion': 'M640 632C640 716 716 742 806 742',
};
