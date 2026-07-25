const getPrediction = async (data) => {
    try {
        const url = process.env.API_URL || 'http://localhost:8080/predict';
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            console.error('API request failed with status:', response.status);
            return { error: 'An error occurred while processing the request' };
        }

        return await response.json();
    } catch (error) {
        console.error('Network or fetch error occurred');
        return { error: 'An error occurred while processing the request' };
    }
};
