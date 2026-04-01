/**
 * CONCEPT 1: Thread Basics
 * ========================
 * A Thread is a lightweight unit of execution within a process.
 * Java provides two ways to create threads:
 *   1. Extending the Thread class
 *   2. Implementing the Runnable interface (preferred)
 *
 * Every Java program starts with the "main" thread.
 * New threads run concurrently — they don't wait for each other.
 */
public class ThreadBasics {

    // --- Way 1: Extend Thread ---
    static class MyThread extends Thread {
        private String name;

        MyThread(String name) {
            this.name = name;
        }

        @Override
        public void run() {
            for (int i = 1; i <= 3; i++) {
                System.out.println("[" + name + "] count = " + i
                        + "  (thread id: " + Thread.currentThread().getId() + ")");
                try { Thread.sleep(300); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        }
    }

    // --- Way 2: Implement Runnable ---
    static class MyRunnable implements Runnable {
        private String name;

        MyRunnable(String name) {
            this.name = name;
        }

        @Override
        public void run() {
            for (int i = 1; i <= 3; i++) {
                System.out.println("[" + name + "] count = " + i
                        + "  (thread id: " + Thread.currentThread().getId() + ")");
                try { Thread.sleep(300); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        }
    }

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Thread Basics ===\n");
        System.out.println("Main thread id: " + Thread.currentThread().getId() + "\n");

        // --- Way 1 ---
        MyThread t1 = new MyThread("Thread-Extend");
        t1.start();   // IMPORTANT: call start(), NOT run()
                      // start() creates a new OS thread; run() just calls the method on the current thread

        // --- Way 2 ---
        Thread t2 = new Thread(new MyRunnable("Thread-Runnable"));
        t2.start();

        // --- Way 3: Lambda (Runnable is a functional interface) ---
        Thread t3 = new Thread(() -> {
            for (int i = 1; i <= 3; i++) {
                System.out.println("[Lambda-Thread] count = " + i
                        + "  (thread id: " + Thread.currentThread().getId() + ")");
                try { Thread.sleep(300); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        });
        t3.start();

        // join() makes the current thread WAIT until t1/t2/t3 finish
        t1.join();
        t2.join();
        t3.join();

        System.out.println("\nAll threads finished. Main thread exits.");
    }
}
