import java.util.*;
import java.util.concurrent.*;

/**
 * CONCEPT 8: Thread-Safe Collections
 * ====================================
 * Regular collections (ArrayList, HashMap) are NOT thread-safe.
 * java.util.concurrent provides high-performance thread-safe alternatives.
 *
 * Key classes:
 *   ConcurrentHashMap   — thread-safe map; much better than Hashtable/synchronizedMap
 *   CopyOnWriteArrayList— safe for many reads, few writes (writes copy the array)
 *   ArrayBlockingQueue  — bounded blocking queue (producer-consumer)
 *   LinkedBlockingQueue — unbounded (or bounded) blocking queue
 *   ConcurrentLinkedQueue— lock-free unbounded FIFO queue
 *
 * Blocking queues are ideal for producer-consumer patterns:
 *   put()  blocks if queue is full
 *   take() blocks if queue is empty
 */
public class ConcurrentCollections {

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Thread-Safe Collections ===\n");

        // ---- 1. ConcurrentHashMap ----
        System.out.println("-- ConcurrentHashMap --");
        ConcurrentHashMap<String, Integer> wordCount = new ConcurrentHashMap<>();
        String[] words = {"apple", "banana", "apple", "cherry", "banana", "apple"};

        // Multiple threads updating the same map safely
        List<Thread> threads = new ArrayList<>();
        for (String word : words) {
            Thread t = new Thread(() ->
                wordCount.merge(word, 1, Integer::sum)  // atomic merge
            );
            threads.add(t);
            t.start();
        }
        for (Thread t : threads) t.join();
        System.out.println("  Word counts: " + wordCount);

        // ---- 2. CopyOnWriteArrayList ----
        System.out.println("\n-- CopyOnWriteArrayList --");
        CopyOnWriteArrayList<String> safeList = new CopyOnWriteArrayList<>();
        Thread writer = new Thread(() -> {
            for (int i = 0; i < 5; i++) {
                safeList.add("item-" + i);
                try { Thread.sleep(50); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        });
        writer.start();
        writer.join();
        System.out.println("  List: " + safeList);

        // ---- 3. ArrayBlockingQueue (producer-consumer) ----
        System.out.println("\n-- ArrayBlockingQueue (Producer-Consumer) --");
        BlockingQueue<Integer> queue = new ArrayBlockingQueue<>(3);  // capacity = 3

        Thread producer = new Thread(() -> {
            for (int i = 1; i <= 6; i++) {
                try {
                    queue.put(i);   // blocks if queue is full
                    System.out.println("  Produced: " + i + "  | queue size: " + queue.size());
                } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        });

        Thread consumer = new Thread(() -> {
            for (int i = 0; i < 6; i++) {
                try {
                    Thread.sleep(200);            // consumer is slower
                    int item = queue.take();      // blocks if queue is empty
                    System.out.println("  Consumed: " + item);
                } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        });

        producer.start();
        consumer.start();
        producer.join();
        consumer.join();

        System.out.println("\nDone.");
    }
}
