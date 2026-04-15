import weka.core.Instances;
import weka.classifiers.trees.J48;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.DenseInstance;
import java.util.Scanner;

public class StudentPredictor {
    public static void main(String[] args) throws Exception {
        DataSource source = new DataSource("data.csv");
        Instances dataset = source.getDataSet();

        dataset.setClassIndex(dataset.numAttributes() - 1);

        J48 tree = new J48();
        tree.buildClassifier(dataset);

        Scanner sc = new Scanner(System.in);

        System.out.print("Enter study hours: ");
        double study = sc.nextDouble();

        System.out.print("Enter attendance: ");
        double attendance = sc.nextDouble();

        System.out.print("Enter previous marks: ");
        double prev = sc.nextDouble();

        DenseInstance newStudent = new DenseInstance(dataset.numAttributes());
        newStudent.setDataset(dataset);

        newStudent.setValue(0, study);
        newStudent.setValue(1, attendance);
        newStudent.setValue(2, prev);

        double result = tree.classifyInstance(newStudent);

        String prediction = dataset.classAttribute().value((int) result);

        System.out.println("Predicted Performance: " + prediction);
    }
}