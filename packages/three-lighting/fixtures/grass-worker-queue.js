// Deliver a known message ordering before the placement worker's next MessageChannel tick.
import '../dist/grass-worker.js';
const receive = self.onmessage;
self.onmessage = ({ data: messages }) => {
  for (const data of messages) receive.call(self, new MessageEvent('message', { data }));
};
