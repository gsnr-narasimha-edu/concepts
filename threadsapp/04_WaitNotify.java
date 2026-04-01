/**
 * CONCEPT 4: wait() / notify() — Thread Communication
 * =====================================================
 * Threads often need to coordinate:
 *   - Producer creates data, Consumer processes it.
 *   - Consumer must WAIT if there's nothing to consume.
 *   - Producer must NOTIFY the consumer when data is ready.
 *
 * Rules:
 *   - wait() and notify() must be called inside a synchronized block.
 *   - wait() releases the lock and suspends the thread.
 *   - notify() wakes up ONE waiting thread (notifyAll() wakes all).
 *   - Always check the condition in a LOOP (spurious wakeups exist).
 */
public class WaitNotify {

    static final Object lock = new Object();
    static String message = null;   // shared data

    // Producer: generates a message
    static class Producer implements Runnable {
        @Override
        public void run() {
            System.out.println("[Producer] Preparing message...");
            try { Thread.sleep(1000); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }

            synchronized (lock) {
                message = "Hello from Producer!";
                System.out.println("[Producer] Message ready: " + message);
                lock.notify();   // wake up the waiting consumer
            }
        }
    }

    // Consumer: waits for and processes the message
    static class Consumer implements Runnable {
        @Override
        public void run() {
            synchronized (lock) {
                System.out.println("[Consumer] Waiting for message...");
                while (message == null) {   // LOOP — not if — guards against spurious wakeups
                    try {
                        lock.wait();   // releases lock, suspends here
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }
                System.out.println("[Consumer] Got message: " + message);
            }
        }
    }

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== wait() / notify() ===\n");

        Thread consumer = new Thread(new Consumer());
        Thread producer = new Thread(new Producer());

        consumer.start();   // consumer starts first, immediately waits
        Thread.sleep(100);  // ensure consumer is waiting before producer starts
        producer.start();

        consumer.join();
        producer.join();

        System.out.println("\nBoth done.");
    }
}
