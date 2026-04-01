/**
 * CONCEPT 5: Deadlock
 * ===================
 * Deadlock occurs when two or more threads are EACH waiting for a lock
 * held by the other — resulting in all of them being stuck forever.
 *
 * Classic scenario (Circular Wait):
 *   Thread-A holds Lock1, waits for Lock2.
 *   Thread-B holds Lock2, waits for Lock1.
 *   => Neither can proceed.
 *
 * Four Coffman conditions must ALL hold for deadlock:
 *   1. Mutual Exclusion  — only one thread holds the lock at a time.
 *   2. Hold & Wait       — a thread holds a lock while waiting for another.
 *   3. No Preemption     — locks can't be forcibly taken away.
 *   4. Circular Wait     — a cycle of threads each waiting on the next.
 *
 * Prevention: always acquire locks in the SAME ORDER.
 */
public class Deadlock {

    static final Object lock1 = new Object();
    static final Object lock2 = new Object();

    // ---- DEADLOCK demo (commented out — would hang the JVM) ----
    static void demonstrateDeadlock() {
        Thread threadA = new Thread(() -> {
            synchronized (lock1) {
                System.out.println("[A] Holding lock1, waiting for lock2...");
                try { Thread.sleep(100); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                synchronized (lock2) {   // <-- blocked because B holds lock2
                    System.out.println("[A] Got both locks!");
                }
            }
        });

        Thread threadB = new Thread(() -> {
            synchronized (lock2) {
                System.out.println("[B] Holding lock2, waiting for lock1...");
                try { Thread.sleep(100); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                synchronized (lock1) {   // <-- blocked because A holds lock1
                    System.out.println("[B] Got both locks!");
                }
            }
        });

        // These two threads will deadlock. Uncommenting will hang!
        // threadA.start();
        // threadB.start();
        System.out.println("[DEADLOCK DEMO SKIPPED to avoid hang]\n");
    }

    // ---- FIXED: always acquire locks in the same order ----
    static void demonstrateFixed() throws InterruptedException {
        System.out.println("-- Fixed version: always lock1 before lock2 --");

        Thread threadA = new Thread(() -> {
            synchronized (lock1) {                   // same order: lock1 first
                System.out.println("[A] Holding lock1...");
                try { Thread.sleep(100); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                synchronized (lock2) {               // then lock2
                    System.out.println("[A] Got lock1 + lock2, doing work.");
                }
            }
        });

        Thread threadB = new Thread(() -> {
            synchronized (lock1) {                   // same order: lock1 first
                System.out.println("[B] Holding lock1...");
                synchronized (lock2) {               // then lock2
                    System.out.println("[B] Got lock1 + lock2, doing work.");
                }
            }
        });

        threadA.start();
        threadB.start();
        threadA.join();
        threadB.join();
        System.out.println("Both finished — no deadlock!");
    }

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Deadlock ===\n");
        demonstrateDeadlock();
        demonstrateFixed();
    }
}
