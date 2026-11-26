// Loaded only after the visitor chooses Enable chat. Keep GPU work off the UI thread.
import { WebWorkerMLCEngineHandler } from 'https://esm.run/@mlc-ai/web-llm@0.2.89';
const handler = new WebWorkerMLCEngineHandler();
self.onmessage = event => handler.onmessage(event);
